"""K2D (DerpK31Duo 1.6: MegaMoE's decode code trimmed; docs/mm-decode-trim.md):
overlay/megamoe_k31_k2d from overlay/megamoe_k31_k2's two headers (K2, the served build). Every edit is a block between
"// K2D>> K31_MM_K2D" and "// <<K2D" lines; without the blocks both headers are K2's byte for byte
(tests/test_mm_k2d_cpu.py); a replaced line stays, between a block that ends in "#else" and one that starts with "#endif".
The trims apply to the decode instantiations alone (BLOCK_M <= 32: DeepGEMM picks BLOCK_M 16
for 1 to 143-316 rows and 32 up to 345-759, so these binaries also run prompt tails and joint calls with fast dispatch
off; every trim keeps every path, only its code's shape changes); BLOCK_M 64 and up compile to K2's code.
DRP_K2D bits (the kernel header's default below; the scheduler header's is 0, for any other kernel that includes it):
  1 roll   the scheduler's per-lane loops over the experts (kNumExpertsPerLane = E / 32 iterations, fully unrolled in K2:
           ~9 KB of code for every 32 experts) not unrolled: one copy of each body. The per-lane counts then live in local
           memory (a dynamic index), the same values in the same order
  2 scan   the scheduler's task lookup (create_task: which expert holds pool block m) by one reduction per 32-expert
           chunk and one scan inside the chunk that holds the block, as K2 bit 4's find_expert does for routes, instead
           of a scan in every chunk: the same task info (the blocks' ranges are disjoint), registers kept
  4 one    the task lookup out of line (a static function taking the counts by value): the four call sites share one
           copy of its code (with bit 2)
  8 warm   (off by default) each epilogue warp's first up task and first down task run twice: once dry, as soon as the
           warp has the task and while the tile's MMA streams its weights, then for real once the tile is in tensor
           memory. The dry pass runs the same instructions on whatever its registers hold and leaves no trace: no
           tensor memory read (the MMA may be writing it), no wait for the tile, no release of the task or of the
           tensor memory stage, no TMA store, no scale bytes, no count or readiness word, no remote row (each a few
           instructions skipped by a predicate); what it writes to shared memory (amax, the staged tile) the real pass
           overwrites behind the same barriers. So the real pass finds its code in the SM's instruction cache; its
           arithmetic and bits are K2's
DRP_GATE_LATE=N (K31_MM_GATE_LATE; the scheduler header's default 0: off, the code absent) goes with any DRP_K2D bits, in
the decode instantiations alone: the fair first wave (fair_gate) opens once all but N of the pairs of SMs hold a task. In
a small call no pair takes its second task before that; as served it waits for every pair, and a one-block kernel of
another stream (the RTX's request) that holds an SM past the call's start keeps the last pair out for as long. That pair
enters when it can and takes what is left. The same tasks and arithmetic: only which pair claims a task, and when, changes
DRP_LEAN bits (K31_MM_LEAN=1: 15; the headers' default 0: off, the code absent) go with any of the above, in the decode
instantiations alone: a call's start without round trips to memory that it does not need. After the dependency wait a CTA
made four in a row before its pair's first task (a control block's word, a flag that nothing here sets, the picks, the
claim), 0.5-1 us each; the values used and the arithmetic are K2's:
  1 flags  what this fork carries for other engines and no control block here ever turns on (a flag that starts a call
           before its predecessor ends, a peer's rows folded into the combine, a call without its combine) compiled out:
           three volatile reads less, one before the wait, one before the picks are counted, one before the last grid sync
  2 rows   no copies of the weights' tensor maps for rows in host memory in a call that has none (four maps a CTA and
           their fences, before its first weight load)
  4 start  the scheduler's first up claim and the dispatch threads' first picks asked for right after the wait, beside
           the control block's words, not one after another; the counts read once (K2 read them again where a fused
           shared expert could have come between)
  8 touch  before the wait, the lines of those first round trips (the claim counters, the control block, the first
           blocks' arrival words) prefetched into the L2: nothing is taken from them there
usage: python3 overlay/make_k2d.py overlay/megamoe_k31_k2/include/deep_gemm overlay/megamoe_k31_k2d/include/deep_gemm"""
import os
import sys

IMPLS, SCHED = "impls/sm100_fp8_fp4_mega_moe_situ.cuh", "scheduler/mega_moe.cuh"
B, E = "// K2D>> K31_MM_K2D\n", "// <<K2D\n"
DEFAULT_BITS = 2


def blk(text):
    return B + text + E


def rep(old, cond, new):
    """`old` replaced under `cond`: a block that ends in #else, the old text, a block that starts with #endif"""
    return blk(f"#if {cond}\n{new}#else\n") + old + blk("#endif\n")


def apply(src, edits, name):
    for old, new in edits:
        n = src.count(old)
        assert n == 1, f"{name}: anchor occurs {n} times: {old[:80]!r}"
        src = src.replace(old, new)
    return src


def loop_at(src, anchor):
    """the text of the loop that starts at the '#pragma unroll' line right after `anchor` (anchor unique): from that line
    to the loop's last character (its closing brace, or the ';' of a one-statement body) and the newline after it"""
    n = src.count(anchor)
    assert n == 1, f"loop anchor occurs {n} times: {anchor[:80]!r}"
    a = src.index(anchor) + len(anchor)
    line_end = src.index("\n", a)
    assert src[a:line_end].strip() == "#pragma unroll", f"no '#pragma unroll' after {anchor[:60]!r}: {src[a:line_end]!r}"
    f = src.index("for (", line_end)
    assert src[line_end + 1:f].strip() == "", "the pragma is not right before the loop"
    depth, i = 0, f + len("for ")
    while True:                                   # the header's closing parenthesis
        c = src[i]
        depth += c == "("
        depth -= c == ")"
        i += 1
        if depth == 0:
            break
    j = i
    while src[j] in " \t\n":
        j += 1
    if src[j] == "{":
        depth = 0
        while True:
            c = src[j]
            depth += c == "{"
            depth -= c == "}"
            j += 1
            if depth == 0:
                break
    else:
        j = src.index(";", j) + 1
    assert src[j] == "\n", f"loop does not end its line: {src[j:j + 40]!r}"
    return src[a:j + 1]


def roll(src, anchor, bit=1, cond="kK2DRoll"):
    """the loop after `anchor` as an `if constexpr (cond)` pair: a copy with '#pragma unroll 1' for the decode
    instantiations, K2's loop (unchanged, in the else branch) for every other"""
    loop = loop_at(src, anchor)
    indent = loop[:len(loop) - len(loop.lstrip(" "))]
    rolled = loop.replace("#pragma unroll\n", "#pragma unroll 1\n", 1)
    new = (blk(f"#if DRP_K2D & {bit}\n{indent}if constexpr ({cond}) {{\n" + rolled + f"{indent}}} else {{\n#endif\n")
           + loop + blk(f"#if DRP_K2D & {bit}\n{indent}}}\n#endif\n"))
    return anchor + loop, anchor + new


# ---------------------------------------------------------------- scheduler
def sched_edits(src):
    e = []
    a = "#pragma once\n"
    e.append((a, a + blk(
        "// DerpK31Duo K2D (1.6, MegaMoE's decode code trimmed): the kernel header of overlay/megamoe_k31_k2d sets DRP_K2D\n"
        "// before it includes this file. Any other kernel that includes this file is scheduled as in K2.\n"
        "#ifndef DRP_K2D\n#define DRP_K2D 0\n#endif\n"
        "// K31_MM_GATE_LATE: the pairs of SMs that the fair first wave (fair_gate) does not wait for; 0: every pair, as K2\n"
        "#ifndef DRP_GATE_LATE\n#define DRP_GATE_LATE 0\n#endif\n"
        "// K31_MM_LEAN: a call's start without the round trips it does not need (bits: overlay/make_k2d.py); 0: as K2\n"
        "#ifndef DRP_LEAN\n#define DRP_LEAN 0\n#endif\n")))

    a = "    static constexpr bool kHasShared = kNumSharedExperts > 0;\n"
    e.append((a, a + blk(
        "#if DRP_K2D\n"
        "    // K2D: the decode instantiations (BLOCK_M 16 / 32) take the trims; every other keeps K2's code\n"
        "    static constexpr bool kK2DDecode = BLOCK_M <= 32;\n"
        "    static constexpr bool kK2DRoll = (DRP_K2D & 1) != 0 and kK2DDecode;\n"
        "    static constexpr bool kK2DScan = (DRP_K2D & 2) != 0 and kK2DDecode;\n"
        "#endif\n"
        "#if DRP_GATE_LATE\n"
        "    DG_STATIC_ASSERT(DRP_GATE_LATE > 0 and DRP_GATE_LATE < kNumSMs / 2, \"DRP_GATE_LATE: pairs of SMs, fewer than the grid's\");\n"
        "    static constexpr uint32_t kGateLate = BLOCK_M <= 32 ? DRP_GATE_LATE : 0;\n"
        "#endif\n")))

    # DRP_GATE_LATE: the fair first wave without the last pairs of SMs
    a = ("        const uint32_t target = cute::min(fair_clusters, fair_s1 + fair_s2 + (fair_r1 - drp_h1) + (fair_r2 - drp_h2));\n")
    e.append((a, a + blk(
        "#if DRP_GATE_LATE\n"
        "        // K31_MM_GATE_LATE: the wave opens once all but kGateLate of the clusters hold a task (or all tasks are taken).\n"
        "        // A one-block kernel of another stream (the RTX's request) can hold an SM well past this call's start; the\n"
        "        // cluster that comes there enters last, and every other one would wait for its claim before a second task.\n"
        "        // It takes what is left when it comes. Only who waits for whom changes: each task is computed as before by\n"
        "        // whichever cluster claims it (the claims counted below are this scheduler's own function's plus gate_late)\n"
        "        const uint32_t gate_late = target - cute::min(fair_clusters - kGateLate, target);\n"
        "        const auto fair_claimed = [&]() { return this->fair_claimed() + gate_late; };\n"
        "#endif\n")))

    # DRP_LEAN 4: the first up claim made at the call's start, the counts read once
    a = "    uint32_t fair_published = 0;\n    bool fair_on = false;\n"
    e.append((a, blk(
        "#if DRP_LEAN & 4\n"
        "    // K31_MM_LEAN start: this scheduler's first routed up claim, made right after the dependency wait (the kernel's code;\n"
        "    // lane 0 holds it) beside the call's other first round trips. The first get_next_task_idx on the up tasks' counter\n"
        "    // takes it instead of a new claim; a call without tasks leaves it (SM 0 clears the counters at the end)\n"
        "    DG_STATIC_ASSERT((DRP_K2 & 2) == 0, \"K31_MM_LEAN: not with K2's static first claims\");\n"
        "    uint32_t lean_idx = 0;\n"
        "    mutable bool lean_pending = false;\n"
        "    CUTLASS_DEVICE void lean_first(const uint32_t claim) {\n"
        "        lean_idx = claim;\n"
        "        lean_pending = true;\n"
        "    }\n"
        "#endif\n") + a))
    a = ("    template <uint32_t kNumClusters>\n"
         "    CUTLASS_DEVICE bool get_next_task_idx(const uint32_t* task_count_ptr, const uint32_t& num_m_blocks,\n"
         "                                          uint32_t& m_block_idx, uint32_t& n_cluster_idx) const {\n")
    e.append((a, a + blk(
        "#if DRP_LEAN & 4\n"
        "        if (lean_pending and task_count_ptr == workspace.get_l1_task_count_ptr()) {   // (one queue per task kind)\n"
        "            lean_pending = false;\n"
        "            const uint32_t task_idx = ptx::exchange(lean_idx, 0);\n"
        "            m_block_idx = task_idx / kNumClusters;\n"
        "            n_cluster_idx = task_idx % kNumClusters;\n"
        "            return task_idx < num_m_blocks * kNumClusters;\n"
        "        }\n"
        "#endif\n")))
    a = "        fetch_expert_recv_count(fd_counts != nullptr);\n"
    e.append((a, blk("#if DRP_LEAN & 4\n        if (BLOCK_M > 32 or kHasShared or fd_counts == nullptr)   // (else: read above, nothing since)\n#endif\n") + a))

    # bit 1: the per-lane loops
    e.append(roll(src, "    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const {\n"
                       "        uint32_t valid_value = 0;\n"))
    e.append(roll(src, "    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx) const {\n"
                       "        uint32_t num_blocks = 0;\n"))
    e.append(roll(src, "    CUTLASS_DEVICE uint32_t get_num_total_tokens() const {\n"
                       "        uint32_t sum = 0;\n"))
    e.append(roll(src, "        uint32_t base = 0, hit_v = 0, hit_base = 0, hit_i = 0;\n"
                       "        bool found = false;\n"))
    e.append(roll(src, "                        asm volatile(\"trap;\");\n"
                       "                    }\n"
                       "                }\n"
                       "            }\n"))
    e.append(roll(src, "        // NOTES: each lane caches experts at indices (i * 32 + lane_idx)\n"))
    e.append(roll(src, "        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);\n"
                       "        uint32_t block_offset = 0;\n"))

    # bits 2 / 4: the task lookup by chunk totals (and out of line)
    a = ("    CUTLASS_DEVICE task_info_t create_task(const BlockPhase& block_phase,\n"
         "                                        const uint32_t& m_block_idx,\n"
         "                                        const uint32_t& n_cluster_idx,\n"
         "                                        const uint32_t& shape_n,\n"
         "                                        const uint32_t& shape_k) const {\n")
    e.append((a, blk(
        "#if DRP_K2D & 2\n"
        "    // K2D scan: the expert that holds pool block m_block_idx. The blocks of chunk i (experts i * 32 + lane) follow\n"
        "    // those of chunks 0..i-1, so one reduction per chunk finds the chunk (uniform across the warp: the totals and\n"
        "    // the running base are), then one inclusive scan inside it the owner lane: what K2's scan in every chunk finds\n"
        "    // (the ranges are disjoint; lanes past the experts count 0 rows), with no owner the same zero fields. With bit 1\n"
        "    // the chunk loop is not unrolled; with bit 4 the function is out of line (one copy for the four call sites)\n"
        "    // (static, the counts by value: a member function out of line would take the scheduler's address, and an object\n"
        "    // whose address leaves the kernel's code stays in local memory in every warp role)\n"
        "    struct K2DCounts { uint32_t v[kNumExpertsPerLane]; };\n"
        "#if DRP_K2D & 4\n"
        "    static __device__ __noinline__\n"
        "#else\n"
        "    static CUTLASS_DEVICE\n"
        "#endif\n"
        "    task_info_t k2d_create_task(const K2DCounts counts, const BlockPhase block_phase, const uint32_t m_block_idx,\n"
        "                                const uint32_t n_cluster_idx, const uint32_t shape_n, const uint32_t shape_k) {\n"
        "        const uint32_t lane_idx = ptx::get_lane_idx();\n"
        "        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);\n"
        "        uint32_t base = 0, hit_base = 0, hit_i = 0, hit_n = 0;\n"
        "        bool found = false;\n"
        "        #pragma unroll (kK2DRoll ? 1 : kNumExpertsPerLane)\n"
        "        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {\n"
        "            const uint32_t n = counts.v[i];\n"
        "            const uint32_t total = __reduce_add_sync(0xffffffff, math::ceil_div(n, BLOCK_M));\n"
        "            const bool here = not found and m_block_idx < base + total;\n"
        "            hit_base = here ? base : hit_base;\n"
        "            hit_i = here ? i : hit_i;\n"
        "            hit_n = here ? n : hit_n;\n"
        "            found = found or here;\n"
        "            base += total;\n"
        "        }\n"
        "        if (found) {\n"
        "            const uint32_t expert_idx = hit_i * 32 + lane_idx;\n"
        "            const uint32_t num_m_blocks = math::ceil_div(hit_n, BLOCK_M);\n"
        "            const uint32_t lane_pool_block_offset = hit_base + math::warp_inclusive_sum(num_m_blocks, lane_idx) - num_m_blocks;\n"
        "            const bool is_owner = expert_idx < kNumExpertsPerRank and\n"
        "                m_block_idx >= lane_pool_block_offset and m_block_idx < lane_pool_block_offset + num_m_blocks;\n"
        "            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);\n"
        "            if (owner_mask) {\n"
        "                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);\n"
        "                const uint32_t owner_m_block_idx = m_block_idx - lane_pool_block_offset;\n"
        "                const uint32_t owner_valid_m = cute::min(hit_n - owner_m_block_idx * BLOCK_M, BLOCK_M);\n"
        "                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);\n"
        "                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);\n"
        "                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);\n"
        "            }\n"
        "        }\n"
        "        return result;\n"
        "    }\n"
        "#endif\n") + a + blk(
        "#if DRP_K2D & 2\n"
        "        if constexpr (kK2DScan) {\n"
        "            K2DCounts counts;\n"
        "            #pragma unroll\n"
        "            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i)\n"
        "                counts.v[i] = stored_num_tokens_per_expert[i];\n"
        "            return k2d_create_task(counts, block_phase, m_block_idx, n_cluster_idx, shape_n, shape_k);\n"
        "        }\n"
        "#endif\n")))
    return e


# ---------------------------------------------------------------- kernel
def kernel_edits(src):
    e = []
    a = ("#ifndef DRP_K2_FAIR_X\n#define DRP_K2_FAIR_X 5\n#endif\n// <<K2\n")
    e.append((a, a + blk(
        "// DerpK31Duo K2D (1.6, MegaMoE's decode code trimmed; docs/mm-decode-trim.md): the decode instantiations\n"
        "// (BLOCK_M <= 32) with less code on their path, the same tasks and bits; BLOCK_M 64 and up are K2's code. DRP_K2D bits\n"
        "// (the scheduler header reads them; overlay/make_k2d.py says what each does): 1 the scheduler's per-lane loops not\n"
        "// unrolled, 2 the task lookup by chunk totals, 4 the task lookup out of line, 8 (off by default) the epilogue's first\n"
        "// up and down tasks run once dry before the real pass, so that their code is warm. DRP_GATE_LATE N (off by default:\n"
        "// the scheduler header's 0): the fair first wave does not wait for the last N pairs of SMs. DRP_LEAN (off by default:\n"
        "// 0), bits: 1 what no control block here turns on compiled out, 2 no copies of the host rows' tensor maps in a call\n"
        "// without host rows, 4 the first claim and picks asked for beside the control words, 8 their lines prefetched before\n"
        "// the wait. The lines between\n"
        "// \"// K2D>> K31_MM_K2D\" and \"// <<K2D\" are K2D's; without them both headers are overlay/megamoe_k31_k2's\n"
        "// (tests/test_mm_k2d_cpu.py).\n"
        f"#ifndef DRP_K2D\n#define DRP_K2D {DEFAULT_BITS}\n#endif\n")))
    return e + lean_edits(src)


def lean_edits(src):
    """DRP_LEAN: the call's start (the scheduler's half is in sched_edits)"""
    e = []
    a = "    // Thread indices\n    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;\n"
    e.append((a, blk(
        "#if DRP_LEAN\n"
        "    // K31_MM_LEAN: the decode instantiations' start (see overlay/make_k2d.py)\n"
        "    constexpr bool kLean = BLOCK_M <= 32 and kNumRanks == 1 and kNumLocalityDomains == 1;\n"
        "#endif\n") + a))
    # 8: the first round trips' lines, before the wait
    a = "    // Early shared-weight issue: only B and the scheduling warp may start\n"
    e.append((a, blk(
        "#if DRP_LEAN & 8\n"
        "    // touch: the claim counters (the grid sync's line), the control block, the first 64 blocks' arrival counts and masks,\n"
        "    // asked into the L2 while this CTA waits. No value is taken: each is read where it counts, after the wait\n"
        "    if constexpr (kLean) {\n"
        "        if (warp_idx == kNumDispatchWarps + kNumMMANonEpilogueWarps and lane_idx < 8) {\n"
        "            const void* const line = lane_idx == 0 ? static_cast<const void*>(workspace.get_l1_task_count_ptr()) :\n"
        "                lane_idx == 1 ? static_cast<const void*>(cumulative_local_expert_recv_stats) :\n"
        "                lane_idx < 4 ? static_cast<const void*>(workspace.get_l1_full_count_ptr((lane_idx - 2) * 32)) :\n"
        "                static_cast<const void*>(workspace.get_l2_full_mask_ptr((lane_idx - 4) * 16));\n"
        "            if (line != nullptr)\n"
        "                asm volatile(\"prefetch.global.L2 [%0];\" :: \"l\"(line));\n"
        "        }\n"
        "    }\n"
        "#endif\n") + a))
    # 1: what no control block here turns on
    a = "    const bool r1_flag = kNumRanks == 1 and num_tokens <= 16 and w6p3::ld_volatile_u32(&w6c11->flag_mode) == 1u;\n"
    e.append((a, rep(a, "DRP_LEAN & 1", a.replace("= kNumRanks == 1 and", "= not kLean and kNumRanks == 1 and"))))
    a = "        const bool w6p3_armed_d = kNumRanks == 1 and w6p3_ctl->seg != 0 and w6p3::ld_volatile_s8(w6p3_ctl->has) != -1;\n"
    e.append((a, rep(a, "DRP_LEAN & 1", a.replace("= kNumRanks == 1 and", "= not kLean and kNumRanks == 1 and"))))
    h, a = "        bool w6p3_armed = false;\n", "        if constexpr (kNumRanks == 1) {\n"
    t = "            __syncwarp();\n            if (w6p3_ctl->seg != 0) {\n"
    e.append((h + a + t, h + rep(a, "DRP_LEAN & 1", "        if constexpr (kNumRanks == 1 and not kLean) {\n") + t))
    a = "        const bool w6c11_skip = kNumRanks == 1 and not w6p3_armed and w6p3::ld_volatile_u32(&w6c11->skip_combine) == 1u;\n"
    e.append((a, rep(a, "DRP_LEAN & 1", a.replace("= kNumRanks == 1 and", "= not kLean and kNumRanks == 1 and"))))
    # 2: no host rows, no copies of their maps
    a = "        if (drp_host) {\n"
    t = "            DG_STATIC_ASSERT(kNumSMs <= derpseek_host::kMaxSMs, \"Invalid Derpseek host-map table\");\n"
    e.append((a + t, rep(a, "DRP_LEAN & 2", "        if (drp_host and (not kLean or drp_num_host != 0u)) {\n") + t))
    # 4: the first claim and picks beside the control words
    a = "    // Derpseek exact Grace tier: the control block (see derpseek_host). With it, the per-row token counts go to words\n"
    e.append((a, blk(
        "#if DRP_LEAN & 4\n"
        "    // start: a fast-dispatch call's first round trips asked for together: each dispatch thread's first pick (the counting\n"
        "    // below takes it), the scheduler's first up claim (MegaMoEScheduler::lean_first), the control words right after\n"
        "    int64_t lean_pick = -1;\n"
        "    uint32_t lean_claim = 0u;\n"
        "    const bool lean_fast = kLean and num_tokens <= 64;\n"
        "    if (lean_fast) {\n"
        "        if (thread_idx < kNumDispatchThreads and thread_idx < num_tokens * kNumTopk)\n"
        "            lean_pick = buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[thread_idx];\n"
        "        else if (warp_idx == kNumDispatchWarps + 3 and is_leader_cta and lane_idx == 0)\n"
        "            lean_claim = ptx::atomic_add(workspace.get_l1_task_count_ptr(), 1u);\n"
        "    }\n"
        "#endif\n") + a))
    a = "            for (uint32_t i = thread_idx; i < num_tokens * kNumTopk; i += kNumDispatchThreads) {\n"
    t = "                const int64_t e = fd_topk[i];\n"
    e.append((a + t, rep(a, "DRP_LEAN & 4",
        "            // (the first pick is here; the loop takes a thread's others, in calls of over 8 rows, loaded together as in K2)\n"
        "            if (kLean and lean_pick >= 0)\n"
        "                atomicAdd_block(fd_counts + lean_pick, 1);\n"
        "            for (uint32_t i = thread_idx + (kLean ? kNumDispatchThreads : 0u); i < num_tokens * kNumTopk; i += kNumDispatchThreads) {\n") + t))
    a = "    if (fast_dispatch)\n        scheduler.use_local_counts(fd_counts, fd_ready);\n"
    e.append((a, a + blk("#if DRP_LEAN & 4\n    if (lean_fast)\n        scheduler.lean_first(lean_claim);\n#endif\n")))
    return e


def warm_edits(src):
    """bit 8: the epilogue's first up and first down task, once dry before the real pass (insertions only)"""
    e = []
    a = ("        // Persistently schedule over blocks\n"
         "        uint32_t current_iter_idx = 0;\n"
         "        task_info_t task_info;\n"
         "        while (scheduler.get_next_task(task_info)) {\n")
    e.append((a, a.replace("        while (scheduler.get_next_task(task_info)) {\n", blk(
        "#if DRP_K2D & 8\n"
        "        // K2D warm (bit 8, the decode instantiations): a warp's first up task and first down task run twice, dry\n"
        "        // then real (see overlay/make_k2d.py); every later task once\n"
        "        constexpr bool kK2DWarm = BLOCK_M <= 32;\n"
        "        bool k2d_warm_up = kK2DWarm, k2d_warm_down = kK2DWarm;\n"
        "#endif\n") + "        while (scheduler.get_next_task(task_info)) {\n" + blk(
        "#if DRP_K2D & 8\n"
        "        const bool k2d_up = task_info.block_phase == sched::BlockPhase::Linear1;\n"
        "        const bool k2d_twice = not task_info.is_shared() and (k2d_up ? k2d_warm_up : k2d_warm_down);\n"
        "        if (not task_info.is_shared()) {\n"
        "            k2d_warm_up = k2d_warm_up and not k2d_up;\n"
        "            k2d_warm_down = k2d_warm_down and k2d_up;\n"
        "        }\n"
        "        #pragma unroll 1\n"
        "        for (uint32_t k2d_pass = k2d_twice ? 0u : 1u; k2d_pass < 2u; ++ k2d_pass) {\n"
        "        const bool k2d_dry = k2d_pass == 0u;\n"
        "#endif\n"))))

    a = ("            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;\n"
         "            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);\n")
    e.append((a, a.replace("            shared_storage.tmem_full_barriers", blk(
        "#if DRP_K2D & 8\n"
        "            current_iter_idx -= k2d_dry ? 1u : 0u;   // (the dry pass leaves the stage and its phase to the real one)\n"
        "            if (not k2d_dry)\n"
        "#endif\n") + "            shared_storage.tmem_full_barriers")))

    a = "            // Now we can release the task\n            scheduler.release_task_info();\n"
    e.append((a, a.replace("            scheduler.release_task_info();\n", blk(
        "#if DRP_K2D & 8\n            if (not k2d_dry)\n#endif\n") + "            scheduler.release_task_info();\n")))

    a = ("            const auto release_tmem = [&]() {\n"
         "                ptx::tcgen05_before_thread_sync();\n")
    e.append((a, a.replace("                ptx::tcgen05_before_thread_sync();\n", blk(
        "#if DRP_K2D & 8\n                if (k2d_dry)\n                    return;\n#endif\n") +
        "                ptx::tcgen05_before_thread_sync();\n")))

    # the dry pass reads no tensor memory: the tile's MMA may be writing it (what the registers then hold is unused)
    a = ("                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,\n"
         "                                                           values[0], values[1], values[2], values[3]);\n"
         "                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,\n"
         "                                                           values[4], values[5], values[6], values[7]);\n")
    e.append((a, blk("#if DRP_K2D & 8\n                    if (not k2d_dry) {\n#endif\n") + a +
              blk("#if DRP_K2D & 8\n                    }\n#endif\n")))

    a = "                        if (warp_idx_in_wg % 2 == 0 and lane_idx < 4) {\n"
    e.append((a, blk("#if DRP_K2D & 8\n                        if (not k2d_dry)\n#endif\n") + a))

    a = "                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {\n"
    e.append((a, blk("#if DRP_K2D & 8\n                    if (not k2d_dry)\n#endif\n") + a))

    a = ("                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);\n"
         "                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n"
         "                    if (task_info.is_shared()) {\n")
    e.append((a, a.replace("                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n", blk(
        "#if DRP_K2D & 8\n                if (not k2d_dry)\n#endif\n") +
        "                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n")))

    a = ("                if (not task_info.is_shared()) {\n"
         "                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n"
         "                        ptx::red_add(\n"
         "                            workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);\n")
    e.append((a, a.replace("                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n", blk(
        "#if DRP_K2D & 8\n                    if (not k2d_dry)\n#endif\n") +
        "                    if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {\n")))

    a = "                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;\n"
    e.append((a, blk("#if DRP_K2D & 8\n                        if (not k2d_dry)\n#endif\n") + a))

    a = ("                // Ensure the next epilogue safe to use shared memory\n"
         "                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);\n"
         "            }\n"
         "        }\n")
    e.append((a, a[:-len("        }\n")] + blk("#if DRP_K2D & 8\n        }\n#endif\n") + "        }\n"))
    return e


def main(plain, out):
    for rel, fn in ((SCHED, sched_edits), (IMPLS, lambda src: kernel_edits(src) + warm_edits(src))):
        src = open(os.path.join(plain, rel)).read()
        dst = apply(src, fn(src), rel)
        os.makedirs(os.path.dirname(os.path.join(out, rel)), exist_ok=True)
        open(os.path.join(out, rel), "w").write(dst)
        print(f"{rel}: {dst.count(B)} blocks, {src.count(chr(10))} -> {dst.count(chr(10))} lines")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
