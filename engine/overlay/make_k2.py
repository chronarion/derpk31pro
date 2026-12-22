"""K2 (DerpK31Duo round 8, design 1): overlay/megamoe_k31_k2 from overlay/megamoe_k31's two headers. Every edit is a
block between "// K2>> K31_MM_K2" and "// <<K2" lines; replaced lines stay, between a block that ends in "#else" and one
that starts with "#endif" (tests/test_mm_k2_cpu.py). usage: python3 overlay/make_k2.py overlay/megamoe_k31/include/deep_gemm \
    overlay/megamoe_k31_k2/include/deep_gemm"""
import os
import sys

plain, out = sys.argv[1], sys.argv[2]
IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
B, E = "// K2>> K31_MM_K2\n", "// <<K2\n"


def blk(text):
    return B + text + E


def apply(src, edits, name):
    for old, new in edits:
        n = src.count(old)
        assert n == 1, f"{name}: anchor occurs {n} times: {old[:80]!r}"
        src = src.replace(old, new)
    return src


# ---------------------------------------------------------------- scheduler
s_edits = []
a = "#pragma once\n"
s_edits.append((a, a + blk(
    "// DerpK31Duo K2 (round 8, design 1): the kernel header of overlay/megamoe_k31_k2 sets DRP_K2 before it includes\n"
    "// this file. Any other kernel that includes this file schedules without K2.\n"
    "#ifndef DRP_K2\n#define DRP_K2 0\n#endif\n#ifndef DRP_K2_FAIR_X\n#define DRP_K2_FAIR_X 5\n#endif\n")))

a = "    uint32_t fair_s1 = 0, fair_s2 = 0, fair_r1 = 0, fair_r2 = 0;\n"
s_edits.append((a, a + blk(
    "#if DRP_K2 & 2\n"
    "    // K2 claim: in a call with static first claims (mainloop) the routed up claims from the counter start at\n"
    "    // k2_l1_base = kNumSMs / 2, and k2_first marks this scheduler's first routed claim: its own cluster's up task\n"
    "    uint32_t k2_l1_base = 0;\n"
    "    bool k2_first = false;\n"
    "#endif\n")))

a = ("        const uint32_t target = cute::min(fair_clusters, fair_s1 + fair_s2 + (fair_r1 - drp_h1) + (fair_r2 - drp_h2));\n")
s_edits.append((a, a + blk(
    "#if DRP_K2 & 1\n"
    "        // K2 fair: with DRP_K2_FAIR_X tasks per cluster or more, a cluster that enters late still finds work, so the\n"
    "        // clusters that started do not wait for the late ones' first claims (beside the shared gate/up they idled until\n"
    "        // the late clusters had entered, set up and claimed). Smaller calls keep the fair wave: without it the early\n"
    "        // clusters claim most of a small call and its down tasks wait on up tasks queued behind other clusters' work\n"
    "        // (tests/test_mm_k2_cpu.py's model: 6 experts beside 6-18 us of overlap 4-11 us longer)\n"
    "        if (fair_s1 + fair_s2 + (fair_r1 - drp_h1) + (fair_r2 - drp_h2) >= DRP_K2_FAIR_X * fair_clusters)\n"
    "            return;\n"
    "#endif\n")))

a = ("    CUTLASS_DEVICE uint32_t get_num_total_pool_blocks() const {\n"
     "        return get_pool_block_offset(kNumExpertsPerRank);\n"
     "    }\n")
s_edits.append((a, a + blk(
    "#if DRP_K2 & 4\n"
    "    // K2 walk: the call's routes (every expert's count, one reduction), and the expert that holds route token_idx\n"
    "    // (routes in expert order) without a walk from row 0 (one get_num_tokens, E / 32 selects and a shuffle, per\n"
    "    // row): one reduction per 32-row chunk of the packed (routes << 16 | pool blocks) words, then one scan inside the\n"
    "    // chunk that holds the route. Fast dispatch only (<= 64 rows: at most 1,024 routes and pool blocks, 16 bits\n"
    "    // each). Sets what the walk would have set for that expert: index, first and end route, pool block offset\n"
    "    CUTLASS_DEVICE uint32_t get_num_total_tokens() const {\n"
    "        uint32_t sum = 0;\n"
    "        #pragma unroll\n"
    "        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i)\n"
    "            sum += stored_num_tokens_per_expert[i];\n"
    "        return __reduce_add_sync(0xffffffff, sum);\n"
    "    }\n"
    "    CUTLASS_DEVICE void find_expert(const uint32_t& token_idx, int& expert_idx, uint32_t& start_idx,\n"
    "                                    uint32_t& end_idx, uint32_t& pool_block_offset) const {\n"
    "        const uint32_t lane_idx = ptx::get_lane_idx();\n"
    "        uint32_t base = 0, hit_v = 0, hit_base = 0, hit_i = 0;\n"
    "        bool found = false;\n"
    "        #pragma unroll\n"
    "        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {\n"
    "            const uint32_t n = stored_num_tokens_per_expert[i];\n"
    "            const uint32_t v = (n << 16) | math::ceil_div(n, BLOCK_M);\n"
    "            const uint32_t total = __reduce_add_sync(0xffffffff, v);\n"
    "            const bool here = not found and token_idx < ((base + total) >> 16);\n"
    "            hit_v = here ? v : hit_v;\n"
    "            hit_base = here ? base : hit_base;\n"
    "            hit_i = here ? i : hit_i;\n"
    "            found = found or here;\n"
    "            base += total;\n"
    "        }\n"
    "        const uint32_t incl = math::warp_inclusive_sum(hit_v, lane_idx);\n"
    "        const uint32_t l = static_cast<uint32_t>(__ffs(__ballot_sync(0xffffffff, token_idx < ((hit_base + incl) >> 16))) - 1);\n"
    "        const uint32_t incl_l = ptx::exchange(incl, l), v_l = ptx::exchange(hit_v, l);\n"
    "        expert_idx = static_cast<int>(hit_i * 32 + l);\n"
    "        end_idx = (hit_base + incl_l) >> 16;\n"
    "        start_idx = end_idx - (v_l >> 16);\n"
    "        pool_block_offset = (hit_base + incl_l - v_l) & 0xffffu;\n"
    "    }\n"
    "#endif\n")))

a = ("                if (not get_next_task_idx<kNumL1Clusters>(workspace.get_l1_task_count_ptr(), num_hbm_m_blocks, m_block_idx, n_cluster_idx)) {\n")
s_edits.append((a, blk(
    "#if DRP_K2 & 2\n"
    "                if (not k2_next_l1(num_hbm_m_blocks, m_block_idx, n_cluster_idx)) {\n"
    "#else\n") + a + blk("#endif\n")))

a = ("    CUTLASS_DEVICE task_info_t get_next_task() {\n")
s_edits.append((a, blk(
    "#if DRP_K2 & 2\n"
    "    // K2 claim: the next routed up task. In a call with static first claims this cluster's own up task first, without\n"
    "    // the atomic, then the counter past the clusters' first tasks (k2_first is the same in every lane: the claim\n"
    "    // stays warp-wide); otherwise the image's claim\n"
    "    CUTLASS_DEVICE bool k2_next_l1(const uint32_t& num_m_blocks, uint32_t& m_block_idx, uint32_t& n_cluster_idx) {\n"
    "        if (k2_l1_base == 0)\n"
    "            return get_next_task_idx<kNumL1Clusters>(workspace.get_l1_task_count_ptr(), num_m_blocks, m_block_idx, n_cluster_idx);\n"
    "        const uint32_t idx = k2_first ? blockIdx.x / 2 :\n"
    "            k2_l1_base + get_next_local_task_idx(workspace.get_l1_task_count_ptr(), 0);\n"
    "        k2_first = false;\n"
    "        m_block_idx = idx / kNumL1Clusters;\n"
    "        n_cluster_idx = idx % kNumL1Clusters;\n"
    "        return idx < num_m_blocks * kNumL1Clusters;\n"
    "    }\n"
    "#endif\n") + a))

a = "                    while (ptx::ld_volatile(workspace.get_l1_task_count_ptr() + i) < num_required_l1_tasks) {\n"
s_edits.append((a, blk(
    "#if DRP_K2 & 2\n"
    "                    // K2 claim: the clusters' first tasks count as claimed (each is the first task of its cluster)\n"
    "                    while (k2_l1_base + ptx::ld_volatile(workspace.get_l1_task_count_ptr() + i) < num_required_l1_tasks) {\n"
    "#else\n") + a + blk("#endif\n")))

a = "            fair_on = kNumLocalityDomains == 1;   // derpk31pro: see fair_published\n"
s_edits.append((a, a + blk(
    "#if DRP_K2 & 2\n"
    "            // K2 claim: static first claims where every cluster's first routed task can be its own up task (one\n"
    "            // claim queue, no fused shared expert ahead of the routed tasks, no host rows, no ring wrap). No\n"
    "            // cluster's second claim can then take a late cluster's first task, so the fair first wave is not needed\n"
    "            if (kNumLocalityDomains == 1 and not kHasShared and drp_hb == 0 and num_total_m_blocks <= kNumRingBlocks) {\n"
    "                k2_l1_base = kNumSMs / 2;\n"
    "                k2_first = true;\n"
    "                fair_on = false;\n"
    "            }\n"
    "#endif\n")))

# ---------------------------------------------------------------- kernel
k_edits = []
a = ("#ifndef DRP_SCHED_DOMAINS\n"
     "#define DRP_SCHED_DOMAINS 1      // 1: one claim queue per task kind (the fork's schedule); 0: the image's per-die queues\n"
     "#endif\n")
k_edits.append((a, a + blk(
    "// DerpK31Duo K2 (round 8, design 1): trims in the served fork, bit-equal: every task computes what it did, only\n"
    "// which cluster claims a task and when changes, and two waits go. DRP_K2 bits:\n"
    "//   1 fair     the fair first wave is skipped in calls with DRP_K2_FAIR_X (5) tasks per cluster or more (round 8 said\n"
    "//              2; the claims model finds smaller calls slower without it)\n"
    "//   2 claim    cluster c's first routed task is up task c, without the atomic; later up claims are kNumSMs / 2 + the\n"
    "//              counter; no fair first wave then (no second claim can take a late cluster's first task). Not in the\n"
    "//              default: a cluster that enters late (beside the shared gate/up) holds its reserved up task until it\n"
    "//              enters, and that expert's down tasks wait for it (tests/test_mm_k2_cpu.py's model: 1.8 us longer than\n"
    "//              bit 1 alone at 18 us of overlap); measured against bit 1 in the units before it serves\n"
    "//   4 walk     a dispatch warp past the call's routes leaves at once; a warp's first route finds its expert by a scan\n"
    "//   8 combine  one rank: the combine items of <= 64 rows do not poll the ready word after the grid sync (it orders\n"
    "//              every down task's stores); each warp's first item's pick ids are read at the epilogue's start\n"
    "// The lines between \"// K2>> K31_MM_K2\" and \"// <<K2\" are K2's; without them both headers are overlay/megamoe_k31's\n"
    "// (tests/test_mm_k2_cpu.py). The scheduler header reads DRP_K2 from here (it is 0 for any other kernel).\n"
    "#ifndef DRP_K2\n#define DRP_K2 13\n#endif\n#ifndef DRP_K2_FAIR_X\n#define DRP_K2_FAIR_X 5\n#endif\n")))

a = "        scheduler.fetch_expert_recv_count(fast_dispatch);\n"
k_edits.append((a, a + blk(
    "#if DRP_K2 & 4\n"
    "        // K2 walk: the call's routes, one reduction of the counts\n"
    "        const uint32_t k2_num_routes = scheduler.get_num_total_tokens();\n"
    "#endif\n")))

a = "            int old_expert_idx = current_expert_idx;\n"
k_edits.append((a, a + blk(
    "#if DRP_K2 & 4\n"
    "            // K2 walk: a warp past the call's routes has nothing to pull (it walked all E rows before it left); in a\n"
    "            // fast-dispatch call a warp's first route finds its expert without the walk, later routes walk on as before\n"
    "            if (token_idx >= k2_num_routes)\n"
    "                break;\n"
    "            if (fast_dispatch and current_expert_idx < 0)\n"
    "                scheduler.find_expert(token_idx, current_expert_idx, expert_start_idx, expert_end_idx, expert_pool_block_offset);\n"
    "#endif\n")))

a = "        const auto warp_idx_in_wg = epilogue_warp_idx % 4;\n"
k_edits.append((a, a + blk(
    "#if DRP_K2 & 8\n"
    "        // K2 combine: the pick ids of this warp's first combine item, read at the epilogue's start (written before this\n"
    "        // kernel's dependency wait, which every epilogue warp has passed; nothing in the call writes them), so that\n"
    "        // neither the grid sync's arrival nor the combine waits for the load\n"
    "        constexpr uint32_t k2_num_pieces = kHidden / 128;\n"
    "        const uint32_t k2_item0 = epilogue_warp_idx * kNumSMs + sm_idx;\n"
    "        int k2_ids0 = -1;\n"
    "        if (kNumRanks == 1 and k2_item0 < num_tokens * k2_num_pieces and lane_idx < kNumTopk)\n"
    "            k2_ids0 = static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[(k2_item0 / k2_num_pieces) * kNumTopk + lane_idx]);\n"
    "#endif\n")))

a = ("                const bool w6p3_add = w6p3_cold and w6p3_ok;\n"
     "                const int stored_topk_slot_idx = lane_idx < kNumTopk ?\n"
     "                    static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :\n"
     "                    (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);\n"
     "                const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);\n"
     "                const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;\n"
     "                const auto peer_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(\n"
     "                    is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);\n"
     "                comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },\n"
     "                                 [&]() { printf(\"DeepGEMM combine peers timeout: rank=%u, token=%u\\n\", sym_buffer.rank_idx, token_idx); });\n")
first, rest = a.split("\n", 1)
first += "\n"
k_edits.append((a, first + blk(
    "#if DRP_K2 & 8\n"
    "                // K2 combine: the first item's ids were read at the epilogue's start, and no ready poll: at one rank every\n"
    "                // slot is this kernel's own store, ordered by the grid sync above (a release / acquire over every CTA)\n"
    "                const int stored_topk_slot_idx = lane_idx < kNumTopk ? (item == k2_item0 ? k2_ids0 :\n"
    "                    static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx])) :\n"
    "                    (kNumSharedExperts > 0 and lane_idx == kNumTopk ? static_cast<int>(kNumTopk) : -1);\n"
    "                const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);\n"
    "#else\n") + rest + blk("#endif\n")))

for rel, edits in ((SCHED, s_edits), (IMPLS, k_edits)):
    src = open(os.path.join(plain, rel)).read()
    dst = apply(src, edits, rel)
    os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
    open(os.path.join(out, rel), "w").write(dst)
    print(f"{rel}: {len(edits)} blocks, {src.count(chr(10))} -> {dst.count(chr(10))} lines")
