// derpk31pro: Derpseek's scheduler changes on the scheduler of the DeepGEMM 2.8.1 vendored in the
// vllm/vllm-openai:kimi-k31 image (per-locality-domain claim queues, kDecodeShaped). Every MegaMoE kernel of the image
// includes this file: without use_local_counts / use_host_lane / use_r1 (only the forked SiTU kernel calls them) it
// schedules exactly as the image's own.
// Modified for Derpseek (2026): expert rows read from host memory, the host-row scheduling lane and
// bounded diagnostic waits. DeepGEMM (MIT, LICENSE.DeepGEMM) with ds41's changes (MIT, engine/LICENSE.ds41).
#pragma once
// K2D>> K31_MM_K2D
// DerpK31Duo K2D (1.6, MegaMoE's decode code trimmed): the kernel header of overlay/megamoe_k31_k2d sets DRP_K2D
// before it includes this file. Any other kernel that includes this file is scheduled as in K2.
#ifndef DRP_K2D
#define DRP_K2D 0
#endif
// K31_MM_GATE_LATE: the pairs of SMs that the fair first wave (fair_gate) does not wait for; 0: every pair, as K2
#ifndef DRP_GATE_LATE
#define DRP_GATE_LATE 0
#endif
// K31_MM_LEAN: a call's start without the round trips it does not need (bits: overlay/make_k2d.py); 0: as K2
#ifndef DRP_LEAN
#define DRP_LEAN 0
#endif
// <<K2D
// K2>> K31_MM_K2
// DerpK31Duo K2 (round 8, design 1): the kernel header of overlay/megamoe_k31_k2 sets DRP_K2 before it includes
// this file. Any other kernel that includes this file schedules without K2.
#ifndef DRP_K2
#define DRP_K2 0
#endif
#ifndef DRP_K2_FAIR_X
#define DRP_K2_FAIR_X 5
#endif
// <<K2

#include <cutlass/arch/barrier.h>
#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/exception.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>

// TODO: add MegaMoE namespace
namespace deep_gemm::sched {

// Derpseek diagnostics: a scheduler / dependency spin that lasts DRP_SPIN_NS reports its state and traps, long before
// DeepGEMM's own barrier timeout (300 s), so a served-engine hang names the wait that never ended
#ifndef DRP_SPIN_NS
#define DRP_SPIN_NS 2000000000ull
#endif
__device__ __forceinline__ uint64_t drp_now() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

// Get minimal L1 warmup waves to ensure no L1 -> L2 deadlock
// constexpr func, no runtime overhead in kernel
CUTLASS_HOST_DEVICE constexpr
int get_num_l1_warmup_waves(
    const int& num_total_m_blocks,
    const int& num_clusters,
    const int& num_l1_n_clusters,
    const int& num_l2_n_clusters) {
    // The first L2 wave may touch multiple M blocks; all their L1 N tasks must be issued first.
    const int num_first_l2_wave_m_blocks = math::constexpr_ceil_div(num_clusters, num_l2_n_clusters);
    const int num_l1_warmup_clusters_for_first_l2_wave = math::constexpr_ceil_div(
        num_first_l2_wave_m_blocks * num_l1_n_clusters, num_clusters);

    // When each M block has more L1 tasks than L2 tasks, the interleaved schedule
    // leaves `(num_l1_pair_n_blocks - num_l2_pair_n_blocks)` extra L1 tasks behind
    // per M block. To avoid deadlock, no L2 task for an M block should be scheduled
    // before that block's L1 tasks have been issued. The last M block is the
    // bottleneck: it needs its own `num_l1_pair_n_blocks` L1 tasks, and the preceding
    // `num_total_m_blocks - 1` M blocks accumulate
    // `(num_total_m_blocks - 1) * (num_l1_pair_n_blocks - num_l2_pair_n_blocks)`
    // pending L1 tasks, so we issue them during the warmup phase. Add one extra
    // CTA-pair wave to cover partial-wave rounding.
    const int num_interleave_cluster_diff_per_m_block =
        num_l1_n_clusters > num_l2_n_clusters ? num_l1_n_clusters - num_l2_n_clusters : 0;
    const int num_warmup_waves_for_interleave_schedule = math::constexpr_ceil_div(
        num_l1_n_clusters + (num_total_m_blocks - 1) * num_interleave_cluster_diff_per_m_block,
        num_clusters) + 1;

    // TODO: may delay combine NVLink
    return cute::max(num_l1_warmup_clusters_for_first_l2_wave, num_warmup_waves_for_interleave_schedule);
}

// Host-side ring capacity helper for the MegaMoE schedule.
CUTLASS_HOST_DEVICE constexpr int get_num_max_live_pool_blocks(
    const int& num_total_m_blocks,
    const int& num_sms,
    const int& hidden,
    const int& intermediate_hidden) {
    constexpr int kMegaMoEBlockN = 128;
    constexpr int kNumCTAsPerCluster = 2;

    DG_UNIFIED_ASSERT((intermediate_hidden * 2) % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0);
    DG_UNIFIED_ASSERT(hidden % (kNumCTAsPerCluster * kMegaMoEBlockN) == 0);
    const int num_clusters = num_sms / kNumCTAsPerCluster;
    const int num_l1_n_clusters = intermediate_hidden * 2 / (kNumCTAsPerCluster * kMegaMoEBlockN);
    const int num_l2_n_clusters = hidden / (kNumCTAsPerCluster * kMegaMoEBlockN);
    const int num_l1_clusters = num_total_m_blocks * num_l1_n_clusters;
    const int num_l1_waves = math::constexpr_ceil_div(num_l1_clusters, num_clusters);
    const int num_min_l1_warmup_waves = get_num_l1_warmup_waves(
        num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters);
    const int num_l1_warmup_waves = cute::min(num_min_l1_warmup_waves, num_l1_waves);
    const int num_l1_warmup_clusters = cute::min(num_l1_warmup_waves * num_clusters, num_l1_clusters);
    const int num_live_blocks_after_warmup = math::constexpr_ceil_div(num_l1_warmup_clusters, num_l1_n_clusters);

    // Conservative closed-form bound for the L2/L1 alternating tail. If L1 advances faster in
    // M-block space (B1 < B2), live blocks can grow by about total_m_blocks * (B2 - B1) / B2.
    // Add one global-wave margin to cover partial waves / pipeline lag.
    // This is slightly larger than the tight bound, but cheaper and simpler.
    // TODO: refactor here
    const int frontier_growth = num_l2_n_clusters > num_l1_n_clusters ?
        math::constexpr_ceil_div(
            num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters) : 0;
    const int wave_margin = math::constexpr_ceil_div(
        num_clusters, cute::min(num_l1_n_clusters, num_l2_n_clusters));
    return cute::min(num_total_m_blocks, num_live_blocks_after_warmup + frontier_growth + wave_margin);
}

// Computation phase for the current block
enum class BlockPhase : uint32_t {
    None = 0,
    Linear1 = 1,
    Linear2 = 2,
    SharedLinear1 = 3,
    SharedLinear2 = 4
};

template <bool kHasSharedExperts>
struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t local_expert_idx;
    uint32_t m_block_idx;
    uint32_t n_cluster_idx;
    uint32_t pool_block_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;

    CUTLASS_HOST_DEVICE
    TaskInfo(): TaskInfo(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0) {}

    CUTLASS_HOST_DEVICE
    TaskInfo(const BlockPhase& block_phase,
             const uint32_t& local_expert_idx,
             const uint32_t& m_block_idx,
             const uint32_t& pair_n_block_idx,
             const uint32_t& pool_block_idx,
             const uint32_t& valid_m,
             const uint32_t& shape_n,
             const uint32_t& shape_k):
        block_phase(block_phase),
        local_expert_idx(local_expert_idx),
        m_block_idx(m_block_idx),
        n_cluster_idx(pair_n_block_idx),
        pool_block_idx(pool_block_idx),
        valid_m(valid_m), shape_n(shape_n), shape_k(shape_k) {}

    CUTLASS_DEVICE
    uint32_t is_valid() const {
        return (block_phase != BlockPhase::None);
    }

    CUTLASS_DEVICE
    uint32_t get_umma_aligned_valid_m() const {
        return math::align(valid_m, 16u);
    }

    CUTLASS_DEVICE uint32_t is_shared() const {
        return kHasSharedExperts ? (block_phase > BlockPhase::Linear2) : false;
    }
};

DG_STATIC_ASSERT(sizeof(sched::TaskInfo<true>) == sizeof(sched::TaskInfo<false>), "Invalid layout");

#if defined(__CUDACC__) or defined(__CLION_IDE__)

// Each finished L1 N block toggles its bit in `l2_full_mask`, so L2 K blocks can start as soon as they are fed
// NOTES: the mask parity per ring generation relies on the ring capacity, see `get_num_max_live_pool_blocks`
template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K>
struct L2KBlockDependency {
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL1BlockNsPerL2KBlock = BLOCK_K / (BLOCK_N / 2);
    static constexpr uint64_t kFullMask = kNumL1BlockNs == 64 ? ~0ull : (1ull << kNumL1BlockNs) - 1;
    DG_STATIC_ASSERT(kNumL1BlockNs <= 64, "Too many L1 N blocks for the L2 readiness mask");
    DG_STATIC_ASSERT(BLOCK_K % (BLOCK_N / 2) == 0, "Invalid L1/L2 shape relationship");

    const uint64_t* mask_ptr;
    uint64_t expected_mask, pending_mask = kFullMask;

    CUTLASS_DEVICE L2KBlockDependency(const uint64_t* mask_ptr, const uint32_t& generation_idx):
        mask_ptr(mask_ptr), expected_mask(generation_idx & 1 ? 0ull : kFullMask) {}

    CUTLASS_DEVICE static void arrive(const uint64_t* mask_ptr, const uint32_t& n_block_idx) {
        ptx::red_xor_rel(mask_ptr, 1ull << n_block_idx);
    }

    // Re-read the mask only when the K block is not fed yet
    CUTLASS_DEVICE void wait(const uint32_t& k_block_idx) {
        const auto k_block_mask = ((1ull << kNumL1BlockNsPerL2KBlock) - 1) << (k_block_idx * kNumL1BlockNsPerL2KBlock);
        uint64_t t0 = 0;
        while (pending_mask & k_block_mask) {
            pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;
            if (t0 == 0) t0 = drp_now();
            else if (drp_now() - t0 > DRP_SPIN_NS) {
                printf("DERPSEEK MegaMoE stuck: L2 k-block %u waits for its L1 N blocks, block %u, pending %llx, mask %llx\n",
                       k_block_idx, blockIdx.x, (unsigned long long) pending_mask, (unsigned long long) k_block_mask);
                asm volatile("trap;");
            }
        }
    }
};

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumExpertsPerRank,
          uint32_t kNumSMs, uint32_t kNumRanks,
          uint32_t kNumRingBlocks, uint32_t kNumLocalityDomains,
          uint32_t kNumSharedExperts = 0,
          bool kDecodeShaped = false,
          uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u),
          uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N,
          uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N,
          uint32_t kNumL1Clusters = kNumL1BlockNs / 2,
          uint32_t kNumL2Clusters = kNumL2BlockNs / 2>
struct MegaMoEScheduler {
    static constexpr bool kHasShared = kNumSharedExperts > 0;
// K2D>> K31_MM_K2D
#if DRP_K2D
    // K2D: the decode instantiations (BLOCK_M 16 / 32) take the trims; every other keeps K2's code
    static constexpr bool kK2DDecode = BLOCK_M <= 32;
    static constexpr bool kK2DRoll = (DRP_K2D & 1) != 0 and kK2DDecode;
    static constexpr bool kK2DScan = (DRP_K2D & 2) != 0 and kK2DDecode;
#endif
#if DRP_GATE_LATE
    DG_STATIC_ASSERT(DRP_GATE_LATE > 0 and DRP_GATE_LATE < kNumSMs / 2, "DRP_GATE_LATE: pairs of SMs, fewer than the grid's");
    static constexpr uint32_t kGateLate = BLOCK_M <= 32 ? DRP_GATE_LATE : 0;
#endif
// <<K2D
    static constexpr uint32_t SHARED_L1_SHAPE_N = L1_SHAPE_N * kNumSharedExperts;
    static constexpr uint32_t SHARED_L1_SHAPE_K = L1_SHAPE_K;
    static constexpr uint32_t SHARED_L2_SHAPE_N = L2_SHAPE_N;
    static constexpr uint32_t SHARED_L2_SHAPE_K = L2_SHAPE_K * kNumSharedExperts;
    using task_info_t = TaskInfo<kHasShared>;

    DG_STATIC_ASSERT(L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    DG_STATIC_ASSERT(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L1_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");
    DG_STATIC_ASSERT(SHARED_L2_SHAPE_K % BLOCK_K == 0, "Invalid shared shape");

    // NOTES: N block counts must be even so that 2 adjacent CTAs in a cluster
    // always land on the same m_block_idx with n_block_idx differing by 1
    DG_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA cluster");
    DG_STATIC_ASSERT(kNumRingBlocks > 0, "Invalid ring buffer config");

    // Workspace
    const layout::Workspace& workspace;

    // Scheduler configs
    static constexpr uint32_t kNumScheduleStages = 2;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    uint32_t sched_stage_idx = 0;
    uint32_t sched_phase = 0;
    Barrier* task_info_full_barriers = nullptr;
    Barrier* task_info_empty_barriers = nullptr;
    task_info_t* task_infos = nullptr;

    // Pre-cached per-expert token counts.
    // Layout: `stored_num_tokens_per_expert[i]` holds expert (i * 32 + lane_idx)'s count.
    uint32_t stored_num_tokens_per_expert[kNumExpertsPerLane] = {};
    uint32_t num_total_m_blocks = 0;

    // Per-scheduler warmup waves; all CTA-pair schedulers together form one global wave.
    static constexpr uint32_t kNumSchedL1WavesDone = 0xffffffffu;
    uint32_t num_sched_l1_waves = 0;

    // Locality domain affinity. When a queue is drained, we try work stealing to ensure load balancing.
    // But when there are few tasks, we disable work stealing to avoid cross-die latency.
    static constexpr uint32_t kNumMinStealWaves = 2;
    DG_STATIC_ASSERT(kNumLocalityDomains == 1 or kNumLocalityDomains == kNumDeviceLocalityDomains, "Invalid locality domain count");
    DG_STATIC_ASSERT(kNumL1Clusters % kNumLocalityDomains == 0 and kNumL2Clusters % kNumLocalityDomains == 0, "Each domain must take whole clusters");
    uint32_t sm_locality_domain_idx = 0;

    CUTLASS_DEVICE explicit MegaMoEScheduler(const layout::Workspace& workspace):
        workspace(workspace) {}

    CUTLASS_DEVICE MegaMoEScheduler(const layout::Workspace& workspace,
                                    Barrier* task_info_full_barriers,
                                    Barrier* task_info_empty_barriers,
                                    task_info_t* task_infos):
        workspace(workspace),
        task_info_full_barriers(task_info_full_barriers),
        task_info_empty_barriers(task_info_empty_barriers),
        task_infos(task_infos) {}

    CUTLASS_DEVICE void advance_sched_pipeline() {
        DG_STATIC_ASSERT(kNumScheduleStages == 2, "Invalid stages");
        sched_stage_idx ^= 1;
        sched_phase ^= sched_stage_idx == 0;
    }

    CUTLASS_DEVICE bool get_next_task(task_info_t& task_info) {
        task_info_full_barriers[sched_stage_idx].wait(sched_phase);
        task_info = task_infos[sched_stage_idx];
        advance_sched_pipeline();
        return task_info.is_valid();
    }

    CUTLASS_DEVICE void release_task_info() const {
        // Complete metadata reads before the scheduler can overwrite this slot.
        ptx::fence_acq_rel_cta();
        task_info_empty_barriers[sched_stage_idx ^ 1].arrive(0u);
    }

    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const {
        uint32_t valid_value = 0;
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        if constexpr (kK2DRoll) {
        #pragma unroll 1
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_num_tokens_per_expert[i] : valid_value;
        }
        } else {
#endif
// <<K2D
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_num_tokens_per_expert[i] : valid_value;
        }
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        }
#endif
// <<K2D
        return ptx::exchange(valid_value, expert_idx % 32);
    }

    // Get pool block offset for a given expert index from a per-lane token count array.
    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx) const {
        uint32_t num_blocks = 0;
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        if constexpr (kK2DRoll) {
        #pragma unroll 1
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            if (i * 32 + ptx::get_lane_idx() < expert_idx)
                num_blocks += math::ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
        }
        } else {
#endif
// <<K2D
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            if (i * 32 + ptx::get_lane_idx() < expert_idx)
                num_blocks += math::ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
        }
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        }
#endif
// <<K2D
        return __reduce_add_sync(0xffffffff, num_blocks);
    }

    CUTLASS_DEVICE uint32_t get_num_total_pool_blocks() const {
        return get_pool_block_offset(kNumExpertsPerRank);
    }
// K2>> K31_MM_K2
#if DRP_K2 & 4
    // K2 walk: the call's routes (every expert's count, one reduction), and the expert that holds route token_idx
    // (routes in expert order) without a walk from row 0 (one get_num_tokens, E / 32 selects and a shuffle, per
    // row): one reduction per 32-row chunk of the packed (routes << 16 | pool blocks) words, then one scan inside the
    // chunk that holds the route. Fast dispatch only (<= 64 rows: at most 1,024 routes and pool blocks, 16 bits
    // each). Sets what the walk would have set for that expert: index, first and end route, pool block offset
    CUTLASS_DEVICE uint32_t get_num_total_tokens() const {
        uint32_t sum = 0;
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        if constexpr (kK2DRoll) {
        #pragma unroll 1
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i)
            sum += stored_num_tokens_per_expert[i];
        } else {
#endif
// <<K2D
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i)
            sum += stored_num_tokens_per_expert[i];
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        }
#endif
// <<K2D
        return __reduce_add_sync(0xffffffff, sum);
    }
    CUTLASS_DEVICE void find_expert(const uint32_t& token_idx, int& expert_idx, uint32_t& start_idx,
                                    uint32_t& end_idx, uint32_t& pool_block_offset) const {
        const uint32_t lane_idx = ptx::get_lane_idx();
        uint32_t base = 0, hit_v = 0, hit_base = 0, hit_i = 0;
        bool found = false;
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        if constexpr (kK2DRoll) {
        #pragma unroll 1
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t n = stored_num_tokens_per_expert[i];
            const uint32_t v = (n << 16) | math::ceil_div(n, BLOCK_M);
            const uint32_t total = __reduce_add_sync(0xffffffff, v);
            const bool here = not found and token_idx < ((base + total) >> 16);
            hit_v = here ? v : hit_v;
            hit_base = here ? base : hit_base;
            hit_i = here ? i : hit_i;
            found = found or here;
            base += total;
        }
        } else {
#endif
// <<K2D
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t n = stored_num_tokens_per_expert[i];
            const uint32_t v = (n << 16) | math::ceil_div(n, BLOCK_M);
            const uint32_t total = __reduce_add_sync(0xffffffff, v);
            const bool here = not found and token_idx < ((base + total) >> 16);
            hit_v = here ? v : hit_v;
            hit_base = here ? base : hit_base;
            hit_i = here ? i : hit_i;
            found = found or here;
            base += total;
        }
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        }
#endif
// <<K2D
        const uint32_t incl = math::warp_inclusive_sum(hit_v, lane_idx);
        const uint32_t l = static_cast<uint32_t>(__ffs(__ballot_sync(0xffffffff, token_idx < ((hit_base + incl) >> 16))) - 1);
        const uint32_t incl_l = ptx::exchange(incl, l), v_l = ptx::exchange(hit_v, l);
        expert_idx = static_cast<int>(hit_i * 32 + l);
        end_idx = (hit_base + incl_l) >> 16;
        start_idx = end_idx - (v_l >> 16);
        pool_block_offset = (hit_base + incl_l - v_l) & 0xffffu;
    }
#endif
// <<K2

    // MEGAMOE_FAST_DISPATCH: per-expert counts in this CTA's shared memory and their ready flag (dsv41 E1: a separate
    // pointer; it was counts[kNumExpertsPerRank], which exists only as alignment padding when kNumExperts % 256 != 0)
    const volatile uint32_t* fd_counts = nullptr;
    // dsv41 R1: the router's ready word (null: griddepcontrol.wait as before) and the fallback counter
    const uint32_t* r1_ready = nullptr;
    uint32_t* r1_fallbacks = nullptr;
    CUTLASS_DEVICE void use_r1(const uint32_t* ready, uint32_t* fallbacks) {
        r1_ready = ready;
        r1_fallbacks = fallbacks;
    }
    CUTLASS_DEVICE void dependency_wait() {
        if (r1_ready != nullptr) {
            uint32_t ok = 1u;
            if ((threadIdx.x & 31u) == 0u) {
                uint64_t t0, t;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
                while (true) {
                    uint32_t v;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(r1_ready) : "memory");
                    if (v != 0u) break;
                    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
                    if (t - t0 > 2000000ull) { ok = 0u; atomicAdd(r1_fallbacks, 1u); break; }
                    __nanosleep(200);
                }
            }
            __syncwarp();
            if (__shfl_sync(0xffffffffu, ok, 0) != 0u) {
                asm volatile("fence.proxy.async.global;" ::: "memory");
                return;
            }
        }
        cudaGridDependencySynchronize();
    }
    const volatile uint32_t* fd_ready = nullptr;
    CUTLASS_DEVICE void use_local_counts(const uint32_t* counts, const uint32_t* ready) {
        fd_counts = counts;
        fd_ready = ready;
    }

    // Derpseek host lane: rows < drp_num_host are host rows (pinned Grace memory, read over NVLink-C2C at ~340 GB/s
    // for the whole link). A host tile holds its SM while its bytes trickle in, so only the last drp_lane clusters
    // claim host tasks (from two counters of the control block); every other cluster claims HBM tasks from the stock
    // counters, offset past the host tasks, and never waits on the link. A lane cluster joins the HBM work once the
    // host tasks are all claimed. Only in L1-first calls (fast dispatch, no ring wrap); otherwise the stock schedule.
    uint32_t drp_num_host = 0;
    uint32_t* drp_cnt = nullptr;     // [0] host L1 claims, [1] host L2 claims; zeroed with the stock counters
    bool drp_is_lane = false;
    uint32_t drp_h1 = 0, drp_h2 = 0; // host L1 / L2 task counts of this call (0: lane off)
    uint32_t drp_hb = 0;             // the host rows' pool blocks of this call (0: lane off): drp_h1 = drp_hb * kNumL1Clusters
    uint32_t drp_state = 2;          // 0 host L1, 1 host L2, 2 HBM tasks
    uint32_t drp_lane_n = 0;         // lane clusters
    CUTLASS_DEVICE void use_host_lane(const uint32_t num_host, uint32_t* cnt, const bool is_lane, const uint32_t lane_n) {
        drp_num_host = num_host;
        drp_cnt = cnt;
        drp_is_lane = is_lane;
        drp_lane_n = lane_n;
    }

    // Fair first wave (fast-dispatch calls): totals per task kind, and this scheduler's valid publishes so far.
    // derpk31pro: only with one locality domain (mainloop sets fair_on). The gate counts claims on one queue per
    // task kind and waits for min(clusters, tasks) of them; with a queue per domain a cluster claims only its
    // domain's tasks (stealing is off in small calls), so that count can stay out of reach and the gate would spin
// K2D>> K31_MM_K2D
#if DRP_LEAN & 4
    // K31_MM_LEAN start: this scheduler's first routed up claim, made right after the dependency wait (the kernel's code;
    // lane 0 holds it) beside the call's other first round trips. The first get_next_task_idx on the up tasks' counter
    // takes it instead of a new claim; a call without tasks leaves it (SM 0 clears the counters at the end)
    DG_STATIC_ASSERT((DRP_K2 & 2) == 0, "K31_MM_LEAN: not with K2's static first claims");
    uint32_t lean_idx = 0;
    mutable bool lean_pending = false;
    CUTLASS_DEVICE void lean_first(const uint32_t claim) {
        lean_idx = claim;
        lean_pending = true;
    }
#endif
// <<K2D
    uint32_t fair_published = 0;
    bool fair_on = false;
    uint32_t fair_s1 = 0, fair_s2 = 0, fair_r1 = 0, fair_r2 = 0;
// K2>> K31_MM_K2
#if DRP_K2 & 2
    // K2 claim: in a call with static first claims (mainloop) the routed up claims from the counter start at
    // k2_l1_base = kNumSMs / 2, and k2_first marks this scheduler's first routed claim: its own cluster's up task
    uint32_t k2_l1_base = 0;
    bool k2_first = false;
#endif
// <<K2
    CUTLASS_DEVICE uint32_t fair_claimed() const {
        // Derpseek host lane: only HBM and shared claims count. Host tasks are claimable by the lane clusters alone, so
        // a first wave that waited for them could never fill (a call with 7 host blocks of 8 deadlocked here)
        return cute::min(ptx::ld_volatile(workspace.get_shared_l1_task_count_ptr()), fair_s1) +
               cute::min(ptx::ld_volatile(workspace.get_shared_l2_task_count_ptr()), fair_s2) +
               cute::min(ptx::ld_volatile(workspace.get_l1_task_count_ptr()), fair_r1 - drp_h1) +
               cute::min(ptx::ld_volatile(workspace.get_l2_task_count_ptr()), fair_r2 - drp_h2);
    }
    // Before a claim: the second one waits until every cluster has one task (or all tasks are taken)
    CUTLASS_DEVICE void fair_gate() {
        if (not fair_on or fair_published != 1)
            return;
        fair_on = false;
        // Derpseek host lane: with host tasks in this call the lane clusters are not gated, and the fair wave is the
        // other clusters over the HBM and shared tasks they can claim
        const bool drp_active = drp_h1 != 0;
        if (drp_active and drp_is_lane)
            return;
        const uint32_t fair_clusters = kNumSMs / 2 - (drp_active ? drp_lane_n : 0u);
        const uint32_t target = cute::min(fair_clusters, fair_s1 + fair_s2 + (fair_r1 - drp_h1) + (fair_r2 - drp_h2));
// K2D>> K31_MM_K2D
#if DRP_GATE_LATE
        // K31_MM_GATE_LATE: the wave opens once all but kGateLate of the clusters hold a task (or all tasks are taken).
        // A one-block kernel of another stream (the RTX's request) can hold an SM well past this call's start; the
        // cluster that comes there enters last, and every other one would wait for its claim before a second task.
        // It takes what is left when it comes. Only who waits for whom changes: each task is computed as before by
        // whichever cluster claims it (the claims counted below are this scheduler's own function's plus gate_late)
        const uint32_t gate_late = target - cute::min(fair_clusters - kGateLate, target);
        const auto fair_claimed = [&]() { return this->fair_claimed() + gate_late; };
#endif
// <<K2D
// K2>> K31_MM_K2
#if DRP_K2 & 1
        // K2 fair: with DRP_K2_FAIR_X tasks per cluster or more, a cluster that enters late still finds work, so the
        // clusters that started do not wait for the late ones' first claims (beside the shared gate/up they idled until
        // the late clusters had entered, set up and claimed). Smaller calls keep the fair wave: without it the early
        // clusters claim most of a small call and its down tasks wait on up tasks queued behind other clusters' work
        // (tests/test_mm_k2_cpu.py's model: 6 experts beside 6-18 us of overlap 4-11 us longer)
        if (fair_s1 + fair_s2 + (fair_r1 - drp_h1) + (fair_r2 - drp_h2) >= DRP_K2_FAIR_X * fair_clusters)
            return;
#endif
// <<K2
        const uint64_t t0 = drp_now();
        while (fair_claimed() < target) {
            if (drp_now() - t0 > DRP_SPIN_NS) {
                if (ptx::get_lane_idx() == 0)
                    printf("DERPSEEK MegaMoE stuck in fair_gate: block %u target %u claimed %u (s1 %u/%u s2 %u/%u l1 %u/%u "
                           "l2 %u/%u host %u/%u %u/%u) lane %d state %u blocks %u\n", blockIdx.x, target, fair_claimed(),
                           ptx::ld_volatile(workspace.get_shared_l1_task_count_ptr()), fair_s1,
                           ptx::ld_volatile(workspace.get_shared_l2_task_count_ptr()), fair_s2,
                           ptx::ld_volatile(workspace.get_l1_task_count_ptr()), fair_r1,
                           ptx::ld_volatile(workspace.get_l2_task_count_ptr()), fair_r2,
                           drp_cnt ? ptx::ld_volatile(drp_cnt) : 0u, drp_h1, drp_cnt ? ptx::ld_volatile(drp_cnt + 1) : 0u, drp_h2,
                           (int) drp_is_lane, drp_state, num_total_m_blocks);
                asm volatile("trap;");
            }
        }
    }

    CUTLASS_DEVICE void fetch_expert_recv_count(const bool counts_ready = false) {
        if (fd_counts != nullptr) {
            if (not counts_ready) {
                const uint64_t t0 = drp_now();
                while (*fd_ready == 0) {
                    if (drp_now() - t0 > DRP_SPIN_NS) {
                        if (ptx::get_lane_idx() == 0)
                            printf("DERPSEEK MegaMoE stuck waiting for the fast-dispatch counts: block %u\n", blockIdx.x);
                        asm volatile("trap;");
                    }
                }
            }
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
            if constexpr (kK2DRoll) {
            #pragma unroll 1
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const auto expert_idx = i * 32 + ptx::get_lane_idx();
                stored_num_tokens_per_expert[i] = expert_idx < kNumExpertsPerRank ? fd_counts[expert_idx] : 0u;
            }
            } else {
#endif
// <<K2D
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
                const auto expert_idx = i * 32 + ptx::get_lane_idx();
                stored_num_tokens_per_expert[i] = expert_idx < kNumExpertsPerRank ? fd_counts[expert_idx] : 0u;
            }
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
            }
#endif
// <<K2D
        } else {
        // NOTES: each lane caches experts at indices (i * 32 + lane_idx)
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        if constexpr (kK2DRoll) {
        #pragma unroll 1
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const auto expert_idx = i * 32 + ptx::get_lane_idx();
            uint64_t value = 0;
            if (expert_idx < kNumExpertsPerRank) {
                do {
                    value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));
                } while (static_cast<uint32_t>(value >> 32) != kNumSMs * kNumRanks);
            }
            stored_num_tokens_per_expert[i] = static_cast<uint32_t>(value);
        }
        } else {
#endif
// <<K2D
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const auto expert_idx = i * 32 + ptx::get_lane_idx();
            uint64_t value = 0;
            if (expert_idx < kNumExpertsPerRank) {
                do {
                    value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));
                } while (static_cast<uint32_t>(value >> 32) != kNumSMs * kNumRanks);
            }
            stored_num_tokens_per_expert[i] = static_cast<uint32_t>(value);
        }
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        }
#endif
// <<K2D
        }
        __syncwarp();

        num_total_m_blocks = get_num_total_pool_blocks();
        const uint32_t num_total_l1_tasks = num_total_m_blocks * kNumL1Clusters;
        const uint32_t num_total_l1_waves = math::ceil_div(num_total_l1_tasks, kNumSMs / 2);
        const uint32_t min_l1_warmup_waves = get_num_l1_warmup_waves(
            num_total_m_blocks, kNumSMs / 2, kNumL1Clusters, kNumL2Clusters);
        num_sched_l1_waves = cute::min(min_l1_warmup_waves, num_total_l1_waves);
        // W6 L1-first (fast dispatch: no ring wrap possible): all routed L1 claims before any routed L2 claim
        if (fd_counts != nullptr and num_total_m_blocks <= kNumRingBlocks)
            num_sched_l1_waves = num_total_l1_waves;
        // Derpseek host lane: host rows come first in the pool, so their tasks are the first L1 / L2 task indices
        drp_h1 = drp_h2 = drp_hb = 0;
        drp_state = 2;
        if (drp_cnt != nullptr and drp_num_host != 0 and fd_counts != nullptr and num_total_m_blocks <= kNumRingBlocks) {
            const uint32_t host_blocks = get_pool_block_offset(drp_num_host);
            drp_hb = host_blocks;
            drp_h1 = host_blocks * kNumL1Clusters;
            drp_h2 = host_blocks * kNumL2Clusters;
            drp_state = (host_blocks != 0 and drp_is_lane) ? 0u : 2u;
        }
    }

// K2D>> K31_MM_K2D
#if DRP_K2D & 2
    // K2D scan: the expert that holds pool block m_block_idx. The blocks of chunk i (experts i * 32 + lane) follow
    // those of chunks 0..i-1, so one reduction per chunk finds the chunk (uniform across the warp: the totals and
    // the running base are), then one inclusive scan inside it the owner lane: what K2's scan in every chunk finds
    // (the ranges are disjoint; lanes past the experts count 0 rows), with no owner the same zero fields. With bit 1
    // the chunk loop is not unrolled; with bit 4 the function is out of line (one copy for the four call sites)
    // (static, the counts by value: a member function out of line would take the scheduler's address, and an object
    // whose address leaves the kernel's code stays in local memory in every warp role)
    struct K2DCounts { uint32_t v[kNumExpertsPerLane]; };
#if DRP_K2D & 4
    static __device__ __noinline__
#else
    static CUTLASS_DEVICE
#endif
    task_info_t k2d_create_task(const K2DCounts counts, const BlockPhase block_phase, const uint32_t m_block_idx,
                                const uint32_t n_cluster_idx, const uint32_t shape_n, const uint32_t shape_k) {
        const uint32_t lane_idx = ptx::get_lane_idx();
        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);
        uint32_t base = 0, hit_base = 0, hit_i = 0, hit_n = 0;
        bool found = false;
        #pragma unroll (kK2DRoll ? 1 : kNumExpertsPerLane)
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const uint32_t n = counts.v[i];
            const uint32_t total = __reduce_add_sync(0xffffffff, math::ceil_div(n, BLOCK_M));
            const bool here = not found and m_block_idx < base + total;
            hit_base = here ? base : hit_base;
            hit_i = here ? i : hit_i;
            hit_n = here ? n : hit_n;
            found = found or here;
            base += total;
        }
        if (found) {
            const uint32_t expert_idx = hit_i * 32 + lane_idx;
            const uint32_t num_m_blocks = math::ceil_div(hit_n, BLOCK_M);
            const uint32_t lane_pool_block_offset = hit_base + math::warp_inclusive_sum(num_m_blocks, lane_idx) - num_m_blocks;
            const bool is_owner = expert_idx < kNumExpertsPerRank and
                m_block_idx >= lane_pool_block_offset and m_block_idx < lane_pool_block_offset + num_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t owner_m_block_idx = m_block_idx - lane_pool_block_offset;
                const uint32_t owner_valid_m = cute::min(hit_n - owner_m_block_idx * BLOCK_M, BLOCK_M);
                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
            }
        }
        return result;
    }
#endif
// <<K2D
    CUTLASS_DEVICE task_info_t create_task(const BlockPhase& block_phase,
                                        const uint32_t& m_block_idx,
                                        const uint32_t& n_cluster_idx,
                                        const uint32_t& shape_n,
                                        const uint32_t& shape_k) const {
// K2D>> K31_MM_K2D
#if DRP_K2D & 2
        if constexpr (kK2DScan) {
            K2DCounts counts;
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i)
                counts.v[i] = stored_num_tokens_per_expert[i];
            return k2d_create_task(counts, block_phase, m_block_idx, n_cluster_idx, shape_n, shape_k);
        }
#endif
// <<K2D
        const uint32_t lane_idx = ptx::get_lane_idx();

        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);
        uint32_t block_offset = 0;
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        if constexpr (kK2DRoll) {
        #pragma unroll 1
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            // Reduce whether task fall in the expert
            const uint32_t expert_idx = i * 32 + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
            const uint32_t inclusive_num_m_blocks = math::warp_inclusive_sum(num_m_blocks, lane_idx);
            const uint32_t lane_pool_block_offset = block_offset + inclusive_num_m_blocks - num_m_blocks;
            const bool is_owner = expert_idx < kNumExpertsPerRank and
                m_block_idx >= lane_pool_block_offset and m_block_idx < lane_pool_block_offset + num_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

            // Exchange the expert info
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t owner_m_block_idx = m_block_idx - lane_pool_block_offset;
                const uint32_t owner_valid_m = cute::min(num_tokens - owner_m_block_idx * BLOCK_M, BLOCK_M);
                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
            }
            block_offset += ptx::exchange(inclusive_num_m_blocks, 31);
        }
        } else {
#endif
// <<K2D
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            // Reduce whether task fall in the expert
            const uint32_t expert_idx = i * 32 + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
            const uint32_t inclusive_num_m_blocks = math::warp_inclusive_sum(num_m_blocks, lane_idx);
            const uint32_t lane_pool_block_offset = block_offset + inclusive_num_m_blocks - num_m_blocks;
            const bool is_owner = expert_idx < kNumExpertsPerRank and
                m_block_idx >= lane_pool_block_offset and m_block_idx < lane_pool_block_offset + num_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

            // Exchange the expert info
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t owner_m_block_idx = m_block_idx - lane_pool_block_offset;
                const uint32_t owner_valid_m = cute::min(num_tokens - owner_m_block_idx * BLOCK_M, BLOCK_M);
                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
            }
            block_offset += ptx::exchange(inclusive_num_m_blocks, 31);
        }
// K2D>> K31_MM_K2D
#if DRP_K2D & 1
        }
#endif
// <<K2D
        return result;
    }

    static CUTLASS_DEVICE uint32_t get_next_local_task_idx(const uint32_t* task_count_ptr, const uint32_t& locality_domain_idx) {
        uint32_t result = 0;
        if (cute::elect_one_sync())
            result = ptx::atomic_add(task_count_ptr + locality_domain_idx, 1u);
        return ptx::exchange(result, 0);
    }

    template <uint32_t kNumClusters>
    static CUTLASS_DEVICE bool get_next_task_idx(const uint32_t* task_count_ptr, const uint32_t& locality_domain_idx, const uint32_t& num_m_blocks,
                                                 uint32_t& m_block_idx, uint32_t& n_cluster_idx) {
        constexpr uint32_t kNumLocalClusters = kNumClusters / kNumLocalityDomains;
        const uint32_t task_idx = get_next_local_task_idx(task_count_ptr, locality_domain_idx);
        if (task_idx >= num_m_blocks * kNumLocalClusters)
            return false;
        m_block_idx = task_idx / kNumLocalClusters;
        n_cluster_idx = locality_domain_idx * kNumLocalClusters + task_idx % kNumLocalClusters;
        return true;
    }

    template <uint32_t kNumClusters>
    CUTLASS_DEVICE bool get_next_task_idx(const uint32_t* task_count_ptr, const uint32_t& num_m_blocks,
                                          uint32_t& m_block_idx, uint32_t& n_cluster_idx) const {
// K2D>> K31_MM_K2D
#if DRP_LEAN & 4
        if (lean_pending and task_count_ptr == workspace.get_l1_task_count_ptr()) {   // (one queue per task kind)
            lean_pending = false;
            const uint32_t task_idx = ptx::exchange(lean_idx, 0);
            m_block_idx = task_idx / kNumClusters;
            n_cluster_idx = task_idx % kNumClusters;
            return task_idx < num_m_blocks * kNumClusters;
        }
#endif
// <<K2D
        if (get_next_task_idx<kNumClusters>(task_count_ptr, sm_locality_domain_idx, num_m_blocks, m_block_idx, n_cluster_idx))
            return true;
        return kNumLocalityDomains > 1 and num_m_blocks * kNumClusters >= kNumMinStealWaves * (kNumSMs / 2) and
               get_next_task_idx<kNumClusters>(task_count_ptr, sm_locality_domain_idx ^ 1, num_m_blocks, m_block_idx, n_cluster_idx);
    }

// K2>> K31_MM_K2
#if DRP_K2 & 2
    // K2 claim: the next routed up task. In a call with static first claims this cluster's own up task first, without
    // the atomic, then the counter past the clusters' first tasks (k2_first is the same in every lane: the claim
    // stays warp-wide); otherwise the image's claim
    CUTLASS_DEVICE bool k2_next_l1(const uint32_t& num_m_blocks, uint32_t& m_block_idx, uint32_t& n_cluster_idx) {
        if (k2_l1_base == 0)
            return get_next_task_idx<kNumL1Clusters>(workspace.get_l1_task_count_ptr(), num_m_blocks, m_block_idx, n_cluster_idx);
        const uint32_t idx = k2_first ? blockIdx.x / 2 :
            k2_l1_base + get_next_local_task_idx(workspace.get_l1_task_count_ptr(), 0);
        k2_first = false;
        m_block_idx = idx / kNumL1Clusters;
        n_cluster_idx = idx % kNumL1Clusters;
        return idx < num_m_blocks * kNumL1Clusters;
    }
#endif
// <<K2
    CUTLASS_DEVICE task_info_t get_next_task() {
        uint32_t m_block_idx, n_cluster_idx;
        // Derpseek host lane: a lane cluster drains the host rows' L1 tasks, then their L2 tasks (one counter each in
        // the control block, for the lane clusters of every locality domain: host rows have no die), then joins the
        // HBM work below. derpk31pro: the image's claims return (pool block, N cluster) instead of a task index
        if (drp_state == 0) {
            const uint32_t idx = get_next_local_task_idx(drp_cnt, 0);
            if (idx < drp_h1)
                return create_task(BlockPhase::Linear1, idx / kNumL1Clusters, idx % kNumL1Clusters, L1_SHAPE_N, L1_SHAPE_K);
            drp_state = 1;
        }
        if (drp_state == 1) {
            // every host L1 task is claimed by now (this lane drained the counter), so no claim-order wait is needed;
            // the L2 K blocks still wait for their L1 N blocks in the consumer (L2KBlockDependency)
            const uint32_t idx = get_next_local_task_idx(drp_cnt + 1, 0);
            if (idx < drp_h2)
                return create_task(BlockPhase::Linear2, idx / kNumL2Clusters, idx % kNumL2Clusters, L2_SHAPE_N, L2_SHAPE_K);
            drp_state = 2;
        }
        // Derpseek host lane: the image's counters (one per locality domain) count the HBM rows' tasks only, i.e. the
        // pool blocks past the host rows' (which come first in the pool); drp_hb = 0 without the lane
        const uint32_t num_hbm_m_blocks = num_total_m_blocks - drp_hb;
        while (true) {
            if (num_sched_l1_waves != kNumSchedL1WavesDone and num_sched_l1_waves) {
                // One local L1 task per scheduler; globally this is one CTA-pair wave.
                if constexpr (kDecodeShaped and BLOCK_M <= 64) {
                    // Without ring reuse (every pool block has its own ring slot), keep claiming L1 tasks until none is
                    // left, then only L2 tasks: no L1 task waits for an L2 consumer then, and the L2 tasks at the tail
                    // are short and nearly all ready. With larger tiles the L1 epilogue is as long as its mainloop, and
                    // the L1/L2 interleaving below balances the two
                    if (num_total_m_blocks > kNumRingBlocks)
                        -- num_sched_l1_waves;
                } else {
                    -- num_sched_l1_waves;
                }

                // No more L1 tasks
// K2>> K31_MM_K2
#if DRP_K2 & 2
                if (not k2_next_l1(num_hbm_m_blocks, m_block_idx, n_cluster_idx)) {
#else
// <<K2
                if (not get_next_task_idx<kNumL1Clusters>(workspace.get_l1_task_count_ptr(), num_hbm_m_blocks, m_block_idx, n_cluster_idx)) {
// K2>> K31_MM_K2
#endif
// <<K2
                    num_sched_l1_waves = kNumSchedL1WavesDone;
                    continue;
                }

                // Create task
                return create_task(BlockPhase::Linear1, drp_hb + m_block_idx, n_cluster_idx, L1_SHAPE_N, L1_SHAPE_K);
            } else {
                if (not get_next_task_idx<kNumL2Clusters>(workspace.get_l2_task_count_ptr(), num_hbm_m_blocks, m_block_idx, n_cluster_idx))
                    break;

                // The next task should be L1
                if (num_sched_l1_waves != kNumSchedL1WavesDone)
                    num_sched_l1_waves = 1;

                // Create task
                auto task_info = create_task(BlockPhase::Linear2, drp_hb + m_block_idx, n_cluster_idx, L2_SHAPE_N, L2_SHAPE_K);

                // Wait until all required L1 tasks are fetched from all scheduling queues (Derpseek host lane: of the
                // HBM rows' blocks; the host rows' L1 tasks are the lane's)
                const auto num_required_l1_tasks = (task_info.pool_block_idx + 1 - drp_hb) * (kNumL1Clusters / kNumLocalityDomains);
                #pragma unroll
                for (uint32_t i = 0; i < kNumLocalityDomains; ++ i) {
                    const uint64_t t0 = drp_now();
// K2>> K31_MM_K2
#if DRP_K2 & 2
                    // K2 claim: the clusters' first tasks count as claimed (each is the first task of its cluster)
                    while (k2_l1_base + ptx::ld_volatile(workspace.get_l1_task_count_ptr() + i) < num_required_l1_tasks) {
#else
// <<K2
                    while (ptx::ld_volatile(workspace.get_l1_task_count_ptr() + i) < num_required_l1_tasks) {
// K2>> K31_MM_K2
#endif
// <<K2
                        if (drp_now() - t0 > DRP_SPIN_NS) {
                            if (ptx::get_lane_idx() == 0)
                                printf("DERPSEEK MegaMoE stuck in the L2 claim-order wait: block %u pool block %u needs %u L1 "
                                       "claims of domain %u, have %u (host blocks %u, h1 %u h2 %u blocks %u waves %u lane %d "
                                       "state %u host claims %u %u)\n",
                                       blockIdx.x, task_info.pool_block_idx, num_required_l1_tasks, i,
                                       ptx::ld_volatile(workspace.get_l1_task_count_ptr() + i), drp_hb, drp_h1, drp_h2,
                                       num_total_m_blocks, num_sched_l1_waves, (int) drp_is_lane, drp_state,
                                       drp_cnt ? ptx::ld_volatile(drp_cnt) : 0u, drp_cnt ? ptx::ld_volatile(drp_cnt + 1) : 0u);
                            asm volatile("trap;");
                        }
                    }
                }
                return task_info;
            }
        }
        return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
    }

    CUTLASS_DEVICE void publish_task(const task_info_t& task_info, const uint32_t& lane_idx) {
        if (lane_idx < 2) {
            task_info_full_barriers[sched_stage_idx].arrive_and_expect_tx(sizeof(task_info_t), lane_idx);
            ptx::st_async_cluster(
                task_infos + sched_stage_idx, task_info,
                lane_idx, task_info_full_barriers[sched_stage_idx]
            );
        }
        __syncwarp();
        advance_sched_pipeline();
    }

    template <BlockPhase kBlockPhase, uint32_t kShapeN, uint32_t kShapeK>
    CUTLASS_DEVICE void shared_mainloop(const uint32_t& num_tokens, const uint32_t& lane_idx, const uint32_t* task_count_ptr) {
        constexpr uint32_t kNumNClusters = kShapeN / BLOCK_N / 2;
        DG_STATIC_ASSERT(kNumNClusters % kNumLocalityDomains == 0, "Each domain must take whole clusters");
        const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
        uint32_t m_block_idx, n_cluster_idx;
        while (true) {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);

            // Use dynamic scheduling to reduce tailing across shared L1/L2 tile shapes.
            fair_gate();
            if (not get_next_task_idx<kNumNClusters>(task_count_ptr, num_m_blocks, m_block_idx, n_cluster_idx))
                break;
            const uint32_t valid_m = cute::min(num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
            publish_task(task_info_t(kBlockPhase, 0, m_block_idx, n_cluster_idx, m_block_idx, valid_m, kShapeN, kShapeK), lane_idx);
            ++ fair_published;
        }
    }

    CUTLASS_DEVICE void mainloop(const uint32_t& num_tokens, const uint8_t* sm_locality_domains) {
        const auto lane_idx = ptx::get_lane_idx();
        sm_locality_domain_idx = kNumLocalityDomains == 1 ? 0u : sm_locality_domains[ptx::get_sm_idx()];

        // Shared L2 tasks go before the routed tasks if one wave fits the dispatch gap, else at the tail
        constexpr uint32_t kNumSharedL2Clusters = SHARED_L2_SHAPE_N / BLOCK_N / 2;
        // Decode: fill the final routed wave with shared L2 instead of parking the first wave on its L1.
        const bool shared_l2_tail = kHasShared && fd_counts != nullptr && BLOCK_M == 16 && num_tokens <= 16;
        const bool is_shared_l2_early = not shared_l2_tail && math::ceil_div(num_tokens, BLOCK_M) * kNumSharedL2Clusters <= kNumSMs / 2;
        const bool early_shared_weights = kHasShared and kNumRanks == 1 and
            fd_counts != nullptr and BLOCK_M == 16 and num_tokens <= 16;
        if (early_shared_weights) {
            // Static, unique shared-L1 ownership avoids touching an old call's
            // global counters before the predecessor/alias lifetime join.
            constexpr uint32_t shared_clusters = SHARED_L1_SHAPE_N / BLOCK_N / 2;
            const uint32_t cluster = blockIdx.x / 2;
            static_assert(shared_clusters <= kNumSMs / 2,
                          "early shared L1 must fit one resident cluster wave");
            if (cluster < shared_clusters) {
                task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
                publish_task(task_info_t(BlockPhase::SharedLinear1, 0, 0, cluster,
                    0, num_tokens, uint32_t(SHARED_L1_SHAPE_N), uint32_t(SHARED_L1_SHAPE_K)), lane_idx);
            }
            // No input-dependent metadata or global workspace was read above.
            dependency_wait();  // dsv41 R1
        }
        if (fd_counts != nullptr) {
            // Fast dispatch: the routed counts are already known, so the first wave can be spread fairly
            fetch_expert_recv_count();
            const uint32_t n_m = math::ceil_div(num_tokens, BLOCK_M);
            fair_s1 = kHasShared and not early_shared_weights ? n_m * (SHARED_L1_SHAPE_N / BLOCK_N / 2) : 0u;
            fair_s2 = (kHasShared and is_shared_l2_early) ? n_m * kNumSharedL2Clusters : 0u;
            fair_r1 = num_total_m_blocks * kNumL1Clusters;
            fair_r2 = num_total_m_blocks * kNumL2Clusters;
            fair_on = kNumLocalityDomains == 1;   // derpk31pro: see fair_published
// K2>> K31_MM_K2
#if DRP_K2 & 2
            // K2 claim: static first claims where every cluster's first routed task can be its own up task (one
            // claim queue, no fused shared expert ahead of the routed tasks, no host rows, no ring wrap). No
            // cluster's second claim can then take a late cluster's first task, so the fair first wave is not needed
            if (kNumLocalityDomains == 1 and not kHasShared and drp_hb == 0 and num_total_m_blocks <= kNumRingBlocks) {
                k2_l1_base = kNumSMs / 2;
                k2_first = true;
                fair_on = false;
            }
#endif
// <<K2
        }
        if constexpr (kHasShared) {
            // Shared expert L1 tasks do not depend on dispatch.
            if (not early_shared_weights)
                shared_mainloop<BlockPhase::SharedLinear1, SHARED_L1_SHAPE_N, SHARED_L1_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l1_task_count_ptr());
            if (is_shared_l2_early)
                shared_mainloop<BlockPhase::SharedLinear2, SHARED_L2_SHAPE_N, SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l2_task_count_ptr());
        }

        // Wait dispatch's results (dsv41 E1: under fast dispatch the fetch above already waited for the ready flag; the
        // shared tasks published since may have reached the epilogue, whose smem_d holds the flag above T = 16)
// K2D>> K31_MM_K2D
#if DRP_LEAN & 4
        if (BLOCK_M > 32 or kHasShared or fd_counts == nullptr)   // (else: read above, nothing since)
#endif
// <<K2D
        fetch_expert_recv_count(fd_counts != nullptr);

        // Generate routed tasks. Keep the original wait -> claim -> publish ordering:
        // `get_next_task()` advances global task counters and must not run before the
        // schedule slot is released by consumers.
        task_info_t task_info;
        do {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
            fair_gate();
            task_info = get_next_task();
            if (task_info.is_valid()) {
                publish_task(task_info, lane_idx);
                ++ fair_published;
            }
        } while (task_info.is_valid());

        if constexpr (kHasShared) {
            if (not is_shared_l2_early)
                shared_mainloop<BlockPhase::SharedLinear2, SHARED_L2_SHAPE_N, SHARED_L2_SHAPE_K>(
                    num_tokens, lane_idx, workspace.get_shared_l2_task_count_ptr());
        }

        // Sentinel.
        task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
        publish_task(task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0), lane_idx);
    }
};

#endif

} // namespace deep_gemm::sched
