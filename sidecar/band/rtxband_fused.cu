// RTX band of derpk31pro: the engine's GB300 side fused into two kernels per MoE call (k31_engine/band.py, K31_BAND_FUSED):
//
//   band_qsend        the call's work list from the router's picks (distinct non-resident band experts by largest
//                     weight, ties by lower id, at most 16; each row's weight for them), the MXFP8 rows of the call's
//                     latent input (DeepGEMM's rule: smallest power-of-two scale with amax / scale <= 448, round to
//                     nearest even, saturating) written straight into the request slot in the band's byte order, then
//                     the tag (release). Replaces band.plan + band.quant + band_send.
//   band_finish_bf16  the bounded wait of band_finish, then the result rows added into the routed latent sum
//                     out [T][3584] bfloat16 in place (float32 add, one rounding). Replaces the memset, band_finish
//                     and the float32 -> bfloat16 add.
//
// Same state block (bandgb::GbState) and mailbox protocol as rtxband_gb300.cu; the two can be mixed call by call.
// K31_BAND_PRIOR (B1, band_prior.cuh): with prior_on, a call past its cap keeps the experts with the largest
// weight x the row's prior chance of being accepted (plan / hint kernel and send alike); prior_on = 0 is today's plan.
// Build: nvcc -O3 -std=c++17 -gencode arch=compute_103a,code=sm_103a -shared -Xcompiler -fPIC -o librtxband_fused.so
//        rtxband_fused.cu
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "band_gb300.cuh"
#include "band_prior.cuh"

namespace {
using namespace bandgb;

constexpr int THREADS = 512, NE = 16, MT = 8, NPMAX = MT * 16, CALL_INTS = 8 + NE + NE * MT;

// Programmatic dependent launch: launched with programmatic stream serialization (rtxband_fused_pdl), a kernel may
// start while the previous one in the stream ends; it waits for that kernel's writes before reading anything and lets
// the next kernel launch at once. Both instructions are no-ops without the launch attribute.
__device__ __forceinline__ void pdl_enter() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// Test-only builds (-DK31_QSEND_STAMPS, tests/test_qsend.py): the GB300's timer at the steps of each send variant,
// into a ring of QS_RING sends per variant (rtxband_fused_stamps). Points: 0 start, 1 plan done, 2 rows quantized
// (variants 1 / 2: in shared memory), 3 rows' stores issued, 4 stores visible (fences done), 5 tag published. Without
// the macro the stamps compile to nothing.
#ifdef K31_QSEND_STAMPS
constexpr int QS_RING = 256, QS_PTS = 8;
__device__ unsigned long long g_qs_stamps[3][QS_RING][QS_PTS];
__device__ unsigned int g_qs_next[3];
#define QS_DECL __shared__ unsigned long long* qs_row;
#define QS_BEGIN(v)                                                                           \
  do {                                                                                        \
    if (threadIdx.x == 0) {                                                                   \
      qs_row = g_qs_stamps[v][atomicAdd(&g_qs_next[v], 1u) % QS_RING];                        \
      for (int qs_i = 1; qs_i < QS_PTS; qs_i++) qs_row[qs_i] = 0;                             \
      qs_row[0] = globaltimer();                                                              \
    }                                                                                         \
  } while (0)
#define QS_AT(i) do { if (threadIdx.x == 0) qs_row[i] = globaltimer(); } while (0)
#define QS_SYNC_AT(i) do { __syncthreads(); QS_AT(i); } while (0)
#else
#define QS_DECL
#define QS_BEGIN(v) do {} while (0)
#define QS_AT(i) do {} while (0)
#define QS_SYNC_AT(i) do {} while (0)
#endif

struct FusedArgs {
  uint8_t* seg;
  GbState* st;
  const int* ids;                      // [T][16] int32 (the router's picks)
  const float* w;                      // [T][16] float32 (their weights)
  const int* row_map;                  // [896]: resident row or -1
  const int* band_map;                 // [896]: band store slot or -1
  const __nv_bfloat16* x;              // [T][3584] the call's latent input rows
  __nv_bfloat16* out;                  // [T][3584] the routed latent sum (finish adds here)
  int* stats;                          // [3]: picks served, past a call's 16 experts, all picks (or null)
  int T, layer, flags, sf_min;
  float alpha, beta;
  unsigned long long timeout_ns;
  int* served;                         // [T][16] or null: 1 where the call's send serves the pick (v3, the cut-mean's
                                       // test: band picks past the cap get the mean instead of nothing)
  const float* msum;                   // [T][3584] float32 or null (v4): the cut picks' mean sum, added with the rows
  float* rstd;                         // [T] or null (v4): rsqrt(mean(out^2) + eps) of the finished BF16 rows, for the
  float eps;                           //   routed up-projection's RMSNorm (w8a16 NORM 2: no statistic prologue)
  float prior[MT];                     // B1: row t's prior chance of being accepted (used when prior_on != 0)
  int prior_on;                        //   0: the cap keeps the largest weights (today's plan)
};

// B1: the kept set by weight x the row's prior, then today's work-list order among the kept experts, written into p_s
// (past the cap: NPMAX). Called by every thread of the CTA after p_s and n_first are final (it has its own barriers);
// the code after it reads p_s exactly as without a prior.
__device__ __forceinline__ void prior_places(const FusedArgs& a, int NP, const int* e_s, const int* b_s,
                                             const float* w_s, const int* f_s, const float* sc_s, int* p_s) {
  __shared__ float k_s[NPMAX], pr_s[MT];
  __shared__ int kp_s[NPMAX];
  const int tid = threadIdx.x;
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  if (tid == 0) {
#pragma unroll
    for (int r = 0; r < MT; r++) pr_s[r] = a.prior[r];    // constant offsets into the argument block
  }
  __syncthreads();
  if (tid < NPMAX) k_s[tid] = bandprior::key(tid, NP, e_s, b_s, w_s, pr_s);
  __syncthreads();
  if (tid < NPMAX) kp_s[tid] = bandprior::kept(tid, NP, e_s, b_s, f_s, k_s, ne);
  __syncthreads();
  if (tid < NPMAX && b_s[tid] >= 0) p_s[tid] = bandprior::place(tid, NP, e_s, f_s, kp_s, sc_s, NPMAX);
  __syncthreads();
}

// The plan / hint kernel (K31_BAND_HINT): the send's planning half, launched right after top-k on the
// band's stream, writes the served flags and stats and publishes the call's band slots as a hint, so the RTX pulls
// those records into its L2 while the latent down-projection still runs; band_qsend then recomputes the same plan
// (same inputs) with served = stats = null and sends the rows.
__global__ void __launch_bounds__(THREADS) band_plan_hint(const FusedArgs a) {
  pdl_enter();
  __shared__ int e_s[NPMAX], b_s[NPMAX], f_s[NPMAX], p_s[NPMAX];
  __shared__ float w_s[NPMAX], sc_s[NPMAX];
  __shared__ int n_first;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  if (tid < NPMAX) {
    int e = -1, b = -1;
    float w = 0.f;
    if (tid < NP) {
      e = a.ids[tid];
      w = a.w[tid];
      if (e >= 0 && e < 896 && a.row_map[e] < 0) b = a.band_map[e];
    }
    e_s[tid] = e; w_s[tid] = w; b_s[tid] = b >= 0 ? b : -1;
  }
  __syncthreads();
  if (tid < NPMAX) {                   // first occurrence of the expert in the call, the expert's largest weight
    int first = 0;
    float sc = -INFINITY;
    if (b_s[tid] >= 0) {
      first = 1;
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (b_s[j] >= 0 && e_s[j] == e) {
          if (j < tid) first = 0;
          sc = fmaxf(sc, w_s[j]);
        }
    }
    f_s[tid] = first; sc_s[tid] = sc;
  }
  __syncthreads();
  if (tid < NPMAX) {                   // place among the distinct experts: by largest weight, ties by lower id
    int pos = -1;
    if (b_s[tid] >= 0) {
      pos = 0;
      const float sc = sc_s[tid];
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (f_s[j] && (sc_s[j] > sc || (sc_s[j] == sc && e_s[j] < e))) pos++;
    }
    p_s[tid] = pos;
  }
  if (tid == 0) {
    int n = 0;
    for (int j = 0; j < NP; j++) n += f_s[j];
    n_first = n;
  }
  __syncthreads();
  if (a.prior_on) prior_places(a, NP, e_s, b_s, w_s, f_s, sc_s, p_s);    // B1 (a uniform branch: a kernel argument)
  // a runtime cap on the call's experts (K31_BAND_MAXE: flags bits 16-23, 0 = the full NE): the RTX's time per call
  // grows with its experts; picks past the cap count as past-16 (cut), as past NE always did
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  const int n_exp = min(n_first, ne);
  if (a.served != nullptr && tid < NP) a.served[tid] = (b_s[tid] >= 0 && p_s[tid] < ne) ? 1 : 0;
  if (tid == 0 && a.stats != nullptr) {
    int served = 0, past = 0, all = 0;
    for (int j = 0; j < NP; j++) {
      all += e_s[j] >= 0;
      if (b_s[j] >= 0) { if (p_s[j] < ne) served++; else past++; }
    }
    atomicAdd(a.stats + 0, served); atomicAdd(a.stats + 1, past); atomicAdd(a.stats + 2, all);
  }
  __shared__ int hint_s[1 + NE];
  if (tid < 1 + NE) hint_s[tid] = 0;
  __syncthreads();
  if (tid < NP && b_s[tid] >= 0 && p_s[tid] < n_exp && f_s[tid]) hint_s[1 + p_s[tid]] = b_s[tid];
  if (tid == 0) hint_s[0] = n_exp;
  __syncthreads();
  if (n_exp > 0) bandgb::hint_body(a.seg, a.st, hint_s);   // uniform branch: n_exp is the same in every thread
}

// K31_BAND_QSEND (1.5, A1): VAR 0 is band_qsend as it was (each 32-input block's eight 4-byte words and its code byte
// stored straight into the request slot in host memory: ~5,000 stores for 5 rows, each its own C2C write); VAR 1 and
// 2 quantize the rows into shared memory first (the same bytes in the same layout) and then write them out in large
// pieces: VAR 1 with 16-byte stores by every thread (~1,200 for 5 rows), VAR 2 with one bulk copy per row
// (cp.async.bulk from shared memory, one thread). The plan, the call header, the fences and the tag are the same.
__device__ __forceinline__ void bulk_store_row(void* gdst, const void* ssrc, uint32_t bytes) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ssrc));
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
               :: "l"(__cvta_generic_to_global(gdst)), "r"(s), "r"(bytes) : "memory");
}

template <int VAR>
__device__ __forceinline__ void band_qsend_t(const FusedArgs& a) {
  pdl_enter();
  QS_DECL
  QS_BEGIN(VAR);
  __shared__ __align__(128) uint8_t rows_s[VAR == 0 ? 16 : MT * ROW_IN];   // VAR 1 / 2: the rows, as in the slot
  __shared__ int e_s[NPMAX], b_s[NPMAX], f_s[NPMAX], p_s[NPMAX];
  __shared__ float w_s[NPMAX], sc_s[NPMAX];
  __shared__ __align__(16) int call_s[CALL_INTS];
  __shared__ int n_first;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  if (tid < NPMAX) {
    int e = -1, b = -1;
    float w = 0.f;
    if (tid < NP) {
      e = a.ids[tid];
      w = a.w[tid];
      if (e >= 0 && e < 896 && a.row_map[e] < 0) b = a.band_map[e];
    }
    e_s[tid] = e; w_s[tid] = w; b_s[tid] = b >= 0 ? b : -1;
  }
  if (tid < CALL_INTS) call_s[tid] = 0;
  __syncthreads();
  if (tid < NPMAX) {                   // first occurrence of the expert in the call, the expert's largest weight
    int first = 0;
    float sc = -INFINITY;
    if (b_s[tid] >= 0) {
      first = 1;
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (b_s[j] >= 0 && e_s[j] == e) {
          if (j < tid) first = 0;
          sc = fmaxf(sc, w_s[j]);
        }
    }
    f_s[tid] = first; sc_s[tid] = sc;
  }
  __syncthreads();
  if (tid < NPMAX) {                   // place among the distinct experts: by largest weight, ties by lower id
    int pos = -1;
    if (b_s[tid] >= 0) {
      pos = 0;
      const float sc = sc_s[tid];
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (f_s[j] && (sc_s[j] > sc || (sc_s[j] == sc && e_s[j] < e))) pos++;
    }
    p_s[tid] = pos;
  }
  if (tid == 0) {
    int n = 0;
    for (int j = 0; j < NP; j++) n += f_s[j];
    n_first = n;
  }
  __syncthreads();
  if (a.prior_on) prior_places(a, NP, e_s, b_s, w_s, f_s, sc_s, p_s);    // B1 (a uniform branch: a kernel argument)
  // a runtime cap on the call's experts (K31_BAND_MAXE: flags bits 16-23, 0 = the full NE): the RTX's time per call
  // grows with its experts; picks past the cap count as past-16 (cut), as past NE always did
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  const int n_exp = min(n_first, ne);
  if (a.served != nullptr && tid < NP) a.served[tid] = (b_s[tid] >= 0 && p_s[tid] < ne) ? 1 : 0;
  if (tid == 0 && a.stats != nullptr) {
    int served = 0, past = 0, all = 0;
    for (int j = 0; j < NP; j++) {
      all += e_s[j] >= 0;
      if (b_s[j] >= 0) { if (p_s[j] < ne) served++; else past++; }
    }
    atomicAdd(a.stats + 0, served); atomicAdd(a.stats + 1, past); atomicAdd(a.stats + 2, all);
  }
  QS_AT(1);
  if (n_exp == 0) {                    // no band expert in this call: nothing goes out (the finish sees tag 0)
    if (tid == 0) a.st->tag = 0;
    QS_AT(5);
    return;
  }
  if (tid == 0) {
    call_s[0] = n_exp; call_s[1] = T; call_s[2] = a.flags & 0xFFFF; call_s[3] = a.sf_min;
    call_s[4] = __float_as_int(a.alpha); call_s[5] = __float_as_int(a.beta);
  }
  __syncthreads();
  if (tid < NP && b_s[tid] >= 0 && p_s[tid] < ne) {    // unused slots stay 0: the service checks all 16
    const int p = p_s[tid];
    if (f_s[tid]) call_s[8 + p] = b_s[tid];
    call_s[8 + NE + p * MT + tid / 16] = __float_as_int(w_s[tid]);
  }
  __syncthreads();
  const unsigned long long seq = a.st->seq + 1;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  if (tid < CALL_BYTES / 16)
    reinterpret_cast<uint4*>(rq + REQ_CALL)[tid] = reinterpret_cast<const uint4*>(call_s)[tid];
  uint8_t* const rows_dst = VAR == 0 ? rq + REQ_ROWS : rows_s;
  for (int blk = tid; blk < T * (H / 32); blk += THREADS) {   // MXFP8 rows, 32 inputs per thread and turn
    const int g = blk / (H / 32), b = blk % (H / 32);
    const uint4* xp = reinterpret_cast<const uint4*>(a.x + (size_t)g * H + b * 32);
    float v[32];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4 u = xp[q];
      const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int r = 0; r < 4; r++) {
        v[q * 8 + 2 * r] = __uint_as_float(wd[r] << 16);
        v[q * 8 + 2 * r + 1] = __uint_as_float(wd[r] & 0xFFFF0000u);
      }
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
    const int code = max((int)((__float_as_uint(amax) + 0x1FFFFFu) >> 23) - 8, 0);
    const float inv = __uint_as_float((uint32_t)(254 - code) << 23);
    uint8_t* row = rows_dst + (size_t)g * ROW_IN;
    const int k0 = b * 32, base = (k0 / 128) * 128 + ((k0 % 128) / 32) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int c = 0; c < 4; c++) {    // inputs i = 16h + 4c .. +3 -> bytes base + 32c + 4h .. +3
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
          word |= (uint32_t)__nv_cvt_float_to_fp8(v[16 * h + 4 * c + j] * inv, __NV_SATFINITE, __NV_E4M3) << (8 * j);
        *reinterpret_cast<uint32_t*>(row + base + 32 * c + 4 * h) = word;
      }
    row[H + b] = (uint8_t)code;
  }
  if constexpr (VAR == 0) {
    QS_SYNC_AT(3);
    fence_sys();
    __syncthreads();
    QS_AT(4);
  } else if constexpr (VAR == 1) {     // the rows out of shared memory in 16-byte stores
    __syncthreads();
    QS_AT(2);
    const int n16 = T * (ROW_IN / 16);
    const uint4* src = reinterpret_cast<const uint4*>(rows_s);
    uint4* dst = reinterpret_cast<uint4*>(rq + REQ_ROWS);
    for (int i = tid; i < n16; i += THREADS) dst[i] = src[i];
    QS_SYNC_AT(3);
    fence_sys();
    __syncthreads();
    QS_AT(4);
  } else {                             // one bulk copy per row: the shared-memory writes made visible to the async
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");   // proxy, the header's stores fenced by their
    if (tid < CALL_BYTES / 16) fence_sys();                         // threads, then thread 0 copies, waits for the
    __syncthreads();                                                // copies' writes and fences them before the tag
    QS_AT(2);
    if (tid == 0) {
      for (int g = 0; g < T; g++)
        bulk_store_row(rq + REQ_ROWS + (size_t)g * ROW_IN, rows_s + (size_t)g * ROW_IN, ROW_IN);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      QS_AT(3);
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
      fence_sys();
      QS_AT(4);
    }
  }
  if (tid == 0) {
    const unsigned long long tag = make_tag(seq, (uint32_t)a.layer, (uint32_t)T);
    st_release_sys_u64(a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT), tag);
    a.st->seq = seq; a.st->tag = tag; a.st->t_pub = globaltimer();
    QS_AT(5);
  }
}

__global__ void __launch_bounds__(THREADS) band_qsend(const FusedArgs a) { band_qsend_t<0>(a); }
__global__ void __launch_bounds__(THREADS) band_qsend_v1(const FusedArgs a) { band_qsend_t<1>(a); }
__global__ void __launch_bounds__(THREADS) band_qsend_v2(const FusedArgs a) { band_qsend_t<2>(a); }

__global__ void __launch_bounds__(THREADS) band_finish_bf16(const FusedArgs a) {
  pdl_enter();
  __shared__ unsigned long long sh[4];
  const int tid = threadIdx.x;
  GbState* st = a.st;
  const unsigned long long tag = st->tag;
  uint8_t* res = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
  if (tid == 0) {
    const unsigned long long t0 = globaltimer();
    unsigned long long status = ST_TIMEOUT;
    if (tag == 0) {
      status = ST_EMPTY;
    } else if (ld_acquire_sys_u64(a.seg + OFF_STATE + STATE_RUNNING) == 0 && ld_acquire_sys_u64(res + RES_TAG) != tag) {
      status = ST_DOWN;
    } else {
      for (;;) {
        if (ld_acquire_sys_u64(res + RES_TAG) == tag) {
          const unsigned long long rs = ld_acquire_sys_u64(res + RES_STATUS);
          status = (rs & RES_ERROR) ? ST_ERROR : (rs & RES_EMPTY) ? ST_EMPTY : ST_ADDED;
          break;
        }
        if (globaltimer() - t0 > a.timeout_ns) break;
      }
    }
    sh[0] = status;
  }
  __syncthreads();
  const unsigned long long status = sh[0];
  if (a.msum != nullptr || a.rstd != nullptr) {
    // v4: out = bf16(out + rows (if added) + msum) with one rounding, and each row's RMS statistic of the result.
    // Element groups of 8: i = tid + j * THREADS; a warp's 32 groups of a turn lie in one row (448 = 14 x 32)
    // the RMS statistic's partial sums: one slot per (row, 32-group chunk), written once and added in index order below
    // (1.6: shared-memory atomics added them in the order the warps arrived, so the statistic's last bits could change
    // from run to run and between kernels; the joint finish must equal this one bit for bit)
    __shared__ float rpart[MT][H / 8 / 32];
    static_assert((H / 8) % 32 == 0, "a warp's 32 groups of a turn lie in one row");
    constexpr int TURNS4 = (MT * (H / 8) + THREADS - 1) / THREADS;
    const bool added = status == ST_ADDED;
    const int T = min(max(a.T, 1), MT), n8 = T * (H / 8);
    constexpr int PASS = 4;              // turns per pass: 4 x (2 row + 1 out loads, 2 msum loads) fit the registers
    for (int base = 0; base < TURNS4; base += PASS) {
      uint4 r0[PASS], r1[PASS], o[PASS];
      float4 m0[PASS], m1[PASS];
#pragma unroll
      for (int j = 0; j < PASS; j++) {
        const int i = tid + (base + j) * THREADS;
        if (base + j < TURNS4 && i < n8) {
          if (added) {
            r0[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
            r1[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
          }
          if (a.msum != nullptr) {
            m0[j] = reinterpret_cast<const float4*>(a.msum)[2 * i];
            m1[j] = reinterpret_cast<const float4*>(a.msum)[2 * i + 1];
          }
          o[j] = reinterpret_cast<const uint4*>(a.out)[i];
        }
      }
#pragma unroll
      for (int j = 0; j < PASS; j++) {
        const int i = tid + (base + j) * THREADS;
        float ss = 0.f;
        if (base + j < TURNS4 && i < n8) {
          float v[8];
          uint32_t* ow = reinterpret_cast<uint32_t*>(&o[j]);
#pragma unroll
          for (int k = 0; k < 4; k++) {
            v[2 * k] = __uint_as_float(ow[k] << 16);
            v[2 * k + 1] = __uint_as_float(ow[k] & 0xFFFF0000u);
          }
          if (added) {
            v[0] += __uint_as_float(r0[j].x); v[1] += __uint_as_float(r0[j].y);
            v[2] += __uint_as_float(r0[j].z); v[3] += __uint_as_float(r0[j].w);
            v[4] += __uint_as_float(r1[j].x); v[5] += __uint_as_float(r1[j].y);
            v[6] += __uint_as_float(r1[j].z); v[7] += __uint_as_float(r1[j].w);
          }
          if (a.msum != nullptr) {
            v[0] += m0[j].x; v[1] += m0[j].y; v[2] += m0[j].z; v[3] += m0[j].w;
            v[4] += m1[j].x; v[5] += m1[j].y; v[6] += m1[j].z; v[7] += m1[j].w;
          }
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
            ow[k] = *reinterpret_cast<const uint32_t*>(&p);
            const float lo = __uint_as_float(ow[k] << 16), hi = __uint_as_float(ow[k] & 0xFFFF0000u);
            ss += lo * lo + hi * hi;
          }
          reinterpret_cast<uint4*>(a.out)[i] = o[j];
        }
        if (a.rstd != nullptr && base + j < TURNS4) {
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
          const int i0 = (tid & ~31) + (base + j) * THREADS;
          if ((tid & 31) == 0 && i0 < n8) rpart[i0 / (H / 8)][(i0 % (H / 8)) / 32] = ss;
        }
      }
    }
    __syncthreads();
    if (a.rstd != nullptr && tid < T) {
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < H / 8 / 32; c++) sum += rpart[tid][c];
      a.rstd[tid] = rsqrtf(sum / (float)H + a.eps);
    }
  } else if (status == ST_ADDED) {     // 8 values per thread and turn: two 16 B loads of float32, one of bfloat16
    // All of a thread's turns (<= MT x 448 / THREADS = 7) load first, then add and store: the result rows sit in host
    // memory (read over C2C), so one round trip instead of one per turn (8.8 us on the chain per call, 11-18 profile)
    constexpr int TURNS = (MT * (H / 8) + THREADS - 1) / THREADS;
    const int n8 = (int)tag_rows(tag) * (H / 8);
    uint4 r0[TURNS], r1[TURNS], o[TURNS];
#pragma unroll
    for (int j = 0; j < TURNS; j++) {
      const int i = tid + j * THREADS;
      if (i < n8) {
        r0[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
        r1[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
        o[j] = reinterpret_cast<const uint4*>(a.out)[i];
      }
    }
#pragma unroll
    for (int j = 0; j < TURNS; j++) {
      const int i = tid + j * THREADS;
      if (i < n8) {
        const float rv[8] = {__uint_as_float(r0[j].x), __uint_as_float(r0[j].y), __uint_as_float(r0[j].z),
                             __uint_as_float(r0[j].w), __uint_as_float(r1[j].x), __uint_as_float(r1[j].y),
                             __uint_as_float(r1[j].z), __uint_as_float(r1[j].w)};
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o[j]);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const float lo = __uint_as_float(ow[k] << 16) + rv[2 * k];
          const float hi = __uint_as_float(ow[k] & 0xFFFF0000u) + rv[2 * k + 1];
          const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
          ow[k] = *reinterpret_cast<const uint32_t*>(&p);
        }
        reinterpret_cast<uint4*>(a.out)[i] = o[j];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    st->status = status;
    if (status == ST_ADDED) st->n_added += 1;
    else if (status == ST_ERROR) st->n_error += 1;
    else if (status == ST_EMPTY) st->n_empty += 1;
    else if (status == ST_DOWN) st->n_down += 1;
    else {
      st->n_timeout += 1;
      if (st->late_tag != 0) st->n_lost += 1;
      st->late_tag = tag;
      st->late_idx = st->idx;
    }
    st->idx += 1;
  }
}

// ---- 1.6, J (Fable round 16, 2.1): a decode batch's band calls in one send launch and one finish launch ----------
// The joint path (K31_DECODE_JOINT=2) used to send its verify blocks' calls one after the other on the band stream (a
// launch and a tag copy each) and to finish them one after the other; a send not yet on an SM when MegaMoE's blocks
// arrived could not start until MegaMoE ended. Here CTA j of one launch is verify block j's send as band_qsend_t
// does it (the same plan, request bytes and tag protocol) with seq = the state's seq at entry + 1 + j: an empty call
// publishes nothing and leaves its seq unused, which the mailbox allows ("a sender may skip seqs ... but never reuses
// one"). The doors go out in seq order (joint_send_end). Every call's tag (0: nothing sent) and publish time go to
// jtags / jtpub; the last CTA to end moves the state's seq past the batch. Block j of the finish launch waits for call j
// with a deadline (band_finish_joint) and adds its rows exactly as band_finish_bf16 does; the state's counters move by
// atomics (today's kernels run one at a time on one stream and update them plainly).
constexpr int JMAX = NSLOT;
struct JointArgs {
  FusedArgs blk[JMAX];                 // block j's call as band_qsend / band_finish_bf16 take it: ids, w, x, served
                                       //   (row-indexed flags), out, msum, rstd and T at block j's rows; one seg / st
  int nb, pad0;                        // blocks (1 .. JMAX)
  unsigned long long* jtags;           // [JMAX] block j's tag (0: nothing sent)
  unsigned long long* jtpub;           // [JMAX] GB300 timer when block j's tag was published (0: nothing sent)
  unsigned long long* jstatus;         // [JMAX] the finish's status per block (ST_*), or null
  unsigned int* jcount;                // [3] the send's tickets (joint_send_end): zero between launches
  unsigned long long* jdone;           // [JMAX] the finish's GB300 timer when call j was done (0: not yet; cleared by
                                       //   the batch's last finishing CTA); jcount[3] / jcount[0]: the finish's tickets
};

// The send's end for call jb (thread 0): its door after call jb - 1's, then the ticket. The doors go out in seq order:
// the RTX poller serves the oldest request above the last one it served, so a later seq seen first would make it pass
// over the earlier one for good (today's sends publish in order by running one after the other). CTAs take their
// calls in the order they started (jcount[1]), so the CTA a wait is for is already running. The last CTA to end moves
// the state's seq past the batch, after every CTA has read it, and clears the words for the next launch.
//   jcount[0]: CTAs ended, jcount[1]: CTAs started, jcount[2]: the call whose turn it is to publish
__device__ __forceinline__ void joint_send_end(const JointArgs& ja, int jb, unsigned long long seq0, uint8_t* door,
                                               unsigned long long tag) {
  while (ld_acquire_gpu_u32(ja.jcount + 2) != (uint32_t)jb) {
  }
  unsigned long long tp = 0;
  if (tag != 0) {
    st_release_sys_u64(door, tag);
    tp = globaltimer();
  }
  ja.jtags[jb] = tag;
  ja.jtpub[jb] = tp;
  st_release_gpu_u32(ja.jcount + 2, (uint32_t)jb + 1u);   // the next call's turn, after this call's door and words
  __threadfence();
  if (atomicAdd(ja.jcount, 1u) == (unsigned)(ja.nb - 1)) {
    __threadfence();
    GbState* st = ja.blk[0].st;
    const volatile unsigned long long* vt = ja.jtags;
    const volatile unsigned long long* vp = ja.jtpub;
    const unsigned long long last = vt[ja.nb - 1];
    unsigned long long tmax = 0;
    for (int j = 0; j < ja.nb; j++) tmax = max(tmax, (unsigned long long)vp[j]);
    st->seq = seq0 + (unsigned long long)ja.nb;
    st->tag = last;                  // as after today's sends: the last call's tag (0 if it was empty)
    if (tmax != 0) st->t_pub = tmax;
    ja.jcount[1] = 0u;
    ja.jcount[2] = 0u;
    ja.jcount[0] = 0u;
  }
}

template <int VAR>
__global__ void __launch_bounds__(THREADS) band_qsend_joint(const JointArgs ja) {
  pdl_enter();
  __shared__ int jb_s;
  __shared__ unsigned long long seq0_s;
  if (threadIdx.x == 0) {
    jb_s = (int)atomicAdd(ja.jcount + 1, 1u);   // this CTA's call: in the order the CTAs started (joint_send_end)
    seq0_s = ja.blk[0].st->seq;                 // read once at entry; only the batch's last CTA moves it
  }
  __syncthreads();
  const int jb = jb_s;
  const FusedArgs& a = ja.blk[jb];
  __shared__ __align__(128) uint8_t rows_s[VAR == 0 ? 16 : MT * ROW_IN];
  __shared__ int e_s[NPMAX], b_s[NPMAX], f_s[NPMAX], p_s[NPMAX];
  __shared__ float w_s[NPMAX], sc_s[NPMAX];
  __shared__ __align__(16) int call_s[CALL_INTS];
  __shared__ int n_first;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  if (tid < NPMAX) {
    int e = -1, b = -1;
    float w = 0.f;
    if (tid < NP) {
      e = a.ids[tid];
      w = a.w[tid];
      if (e >= 0 && e < 896 && a.row_map[e] < 0) b = a.band_map[e];
    }
    e_s[tid] = e; w_s[tid] = w; b_s[tid] = b >= 0 ? b : -1;
  }
  if (tid < CALL_INTS) call_s[tid] = 0;
  __syncthreads();
  if (tid < NPMAX) {
    int first = 0;
    float sc = -INFINITY;
    if (b_s[tid] >= 0) {
      first = 1;
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (b_s[j] >= 0 && e_s[j] == e) {
          if (j < tid) first = 0;
          sc = fmaxf(sc, w_s[j]);
        }
    }
    f_s[tid] = first; sc_s[tid] = sc;
  }
  __syncthreads();
  if (tid < NPMAX) {
    int pos = -1;
    if (b_s[tid] >= 0) {
      pos = 0;
      const float sc = sc_s[tid];
      const int e = e_s[tid];
      for (int j = 0; j < NP; j++)
        if (f_s[j] && (sc_s[j] > sc || (sc_s[j] == sc && e_s[j] < e))) pos++;
    }
    p_s[tid] = pos;
  }
  if (tid == 0) {
    int n = 0;
    for (int j = 0; j < NP; j++) n += f_s[j];
    n_first = n;
  }
  __syncthreads();
  if (a.prior_on) prior_places(a, NP, e_s, b_s, w_s, f_s, sc_s, p_s);
  const int cap = (a.flags >> 16) & 0xFF;
  const int ne = (cap > 0 && cap < NE) ? cap : NE;
  const int n_exp = min(n_first, ne);
  if (a.served != nullptr && tid < NP) a.served[tid] = (b_s[tid] >= 0 && p_s[tid] < ne) ? 1 : 0;
  if (tid == 0 && a.stats != nullptr) {
    int served = 0, past = 0, all = 0;
    for (int j = 0; j < NP; j++) {
      all += e_s[j] >= 0;
      if (b_s[j] >= 0) { if (p_s[j] < ne) served++; else past++; }
    }
    atomicAdd(a.stats + 0, served); atomicAdd(a.stats + 1, past); atomicAdd(a.stats + 2, all);
  }
  const unsigned long long seq0 = seq0_s;
  if (n_exp == 0) {                    // nothing goes out (its seq stays unused); the finish sees tag 0 (status empty)
    if (tid == 0) joint_send_end(ja, jb, seq0, nullptr, 0);
    return;
  }
  if (tid == 0) {
    call_s[0] = n_exp; call_s[1] = T; call_s[2] = a.flags & 0xFFFF; call_s[3] = a.sf_min;
    call_s[4] = __float_as_int(a.alpha); call_s[5] = __float_as_int(a.beta);
  }
  __syncthreads();
  if (tid < NP && b_s[tid] >= 0 && p_s[tid] < ne) {
    const int p = p_s[tid];
    if (f_s[tid]) call_s[8 + p] = b_s[tid];
    call_s[8 + NE + p * MT + tid / 16] = __float_as_int(w_s[tid]);
  }
  __syncthreads();
  const unsigned long long seq = seq0 + 1 + (unsigned long long)jb;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  if (tid < CALL_BYTES / 16)
    reinterpret_cast<uint4*>(rq + REQ_CALL)[tid] = reinterpret_cast<const uint4*>(call_s)[tid];
  uint8_t* const rows_dst = VAR == 0 ? rq + REQ_ROWS : rows_s;
  for (int blk = tid; blk < T * (H / 32); blk += THREADS) {
    const int g = blk / (H / 32), b = blk % (H / 32);
    const uint4* xp = reinterpret_cast<const uint4*>(a.x + (size_t)g * H + b * 32);
    float v[32];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4 u = xp[q];
      const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int r = 0; r < 4; r++) {
        v[q * 8 + 2 * r] = __uint_as_float(wd[r] << 16);
        v[q * 8 + 2 * r + 1] = __uint_as_float(wd[r] & 0xFFFF0000u);
      }
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
    const int code = max((int)((__float_as_uint(amax) + 0x1FFFFFu) >> 23) - 8, 0);
    const float inv = __uint_as_float((uint32_t)(254 - code) << 23);
    uint8_t* row = rows_dst + (size_t)g * ROW_IN;
    const int k0 = b * 32, base = (k0 / 128) * 128 + ((k0 % 128) / 32) * 8;
#pragma unroll
    for (int h = 0; h < 2; h++)
#pragma unroll
      for (int c = 0; c < 4; c++) {
        uint32_t word = 0;
#pragma unroll
        for (int j = 0; j < 4; j++)
          word |= (uint32_t)__nv_cvt_float_to_fp8(v[16 * h + 4 * c + j] * inv, __NV_SATFINITE, __NV_E4M3) << (8 * j);
        *reinterpret_cast<uint32_t*>(row + base + 32 * c + 4 * h) = word;
      }
    row[H + b] = (uint8_t)code;
  }
  if constexpr (VAR == 0) {           // the same steps as band_qsend_t without the test stamps
    fence_sys();
    __syncthreads();
  } else if constexpr (VAR == 1) {
    __syncthreads();
    const int n16 = T * (ROW_IN / 16);
    const uint4* src = reinterpret_cast<const uint4*>(rows_s);
    uint4* dst = reinterpret_cast<uint4*>(rq + REQ_ROWS);
    for (int i = tid; i < n16; i += THREADS) dst[i] = src[i];
    fence_sys();
    __syncthreads();
  } else {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (tid < CALL_BYTES / 16) fence_sys();
    __syncthreads();
    if (tid == 0) {
      for (int g = 0; g < T; g++)
        bulk_store_row(rq + REQ_ROWS + (size_t)g * ROW_IN, rows_s + (size_t)g * ROW_IN, ROW_IN);
      asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
      asm volatile("fence.proxy.async.global;" ::: "memory");
      fence_sys();
    }
  }
  if (tid == 0)
    joint_send_end(ja, jb, seq0, a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT),
                   make_tag(seq, (uint32_t)a.layer, (uint32_t)T));
}

// CTA j: band_finish_bf16 for call j of the batch (its tag from jtags[j]), the CTAs taking their calls in the order they
// started (jcount[3]). The deadline is today's: today the batch's finishes run one after the other, so call j's 60-us
// window (timeout_ns) opens when call j - 1's finish is done, D[j - 1], and D[j] = max(when call j's wait ended,
// D[j - 1]) + its own add + the gap to the next finish (<= 4 us in a graph). Here call j gives up only when timeout_ns has
// passed since its own start AND since D[j - 1]
// (jdone[j - 1], published by call j - 1's CTA, which takes its predecessor's D into account the same way), so no call
// gives up earlier than today's finish would, while every call already in is added at once. The last CTA to end clears
// jdone and the tickets.
__global__ void __launch_bounds__(THREADS) band_finish_joint(const JointArgs ja) {
  pdl_enter();
  __shared__ int jb_s;
  if (threadIdx.x == 0) jb_s = (int)atomicAdd(ja.jcount + 3, 1u);
  __syncthreads();
  const int jb = jb_s;
  const FusedArgs& a = ja.blk[jb];
  __shared__ unsigned long long sh[4];
  const int tid = threadIdx.x;
  GbState* st = a.st;
  const unsigned long long tag = ja.jtags[jb];
  uint8_t* res = a.seg + OFF_RES + (tag_seq(tag) % NSLOT) * RES_BYTES;
  __shared__ unsigned long long tw_s;   // when this call's wait ended (its status decided)
  if (tid == 0) {
    const unsigned long long t0 = globaltimer();
    unsigned long long status = ST_TIMEOUT;
    if (tag == 0) {
      status = ST_EMPTY;
    } else if (ld_acquire_sys_u64(a.seg + OFF_STATE + STATE_RUNNING) == 0 && ld_acquire_sys_u64(res + RES_TAG) != tag) {
      status = ST_DOWN;
    } else {
      for (;;) {
        if (ld_acquire_sys_u64(res + RES_TAG) == tag) {
          const unsigned long long rs = ld_acquire_sys_u64(res + RES_STATUS);
          status = (rs & RES_ERROR) ? ST_ERROR : (rs & RES_EMPTY) ? ST_EMPTY : ST_ADDED;
          break;
        }
        const unsigned long long prev = jb == 0 ? t0 : ld_acquire_gpu_u64(ja.jdone + jb - 1);   // 0: not done yet
        const unsigned long long now = globaltimer();
        if (now - t0 > a.timeout_ns && prev != 0 && now > prev && now - prev > a.timeout_ns) break;
      }
    }
    sh[0] = status;
    tw_s = globaltimer();
  }
  __syncthreads();
  const unsigned long long status = sh[0];
  if (a.msum != nullptr || a.rstd != nullptr) {
    // the RMS statistic's partial sums: one slot per (row, 32-group chunk), written once and added in index order below
    // (1.6: shared-memory atomics added them in the order the warps arrived, so the statistic's last bits could change
    // from run to run and between kernels; the joint finish must equal this one bit for bit)
    __shared__ float rpart[MT][H / 8 / 32];
    static_assert((H / 8) % 32 == 0, "a warp's 32 groups of a turn lie in one row");
    constexpr int TURNS4 = (MT * (H / 8) + THREADS - 1) / THREADS;
    const bool added = status == ST_ADDED;
    const int T = min(max(a.T, 1), MT), n8 = T * (H / 8);
    constexpr int PASS = 4;
    for (int base = 0; base < TURNS4; base += PASS) {
      uint4 r0[PASS], r1[PASS], o[PASS];
      float4 m0[PASS], m1[PASS];
#pragma unroll
      for (int j = 0; j < PASS; j++) {
        const int i = tid + (base + j) * THREADS;
        if (base + j < TURNS4 && i < n8) {
          if (added) {
            r0[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
            r1[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
          }
          if (a.msum != nullptr) {
            m0[j] = reinterpret_cast<const float4*>(a.msum)[2 * i];
            m1[j] = reinterpret_cast<const float4*>(a.msum)[2 * i + 1];
          }
          o[j] = reinterpret_cast<const uint4*>(a.out)[i];
        }
      }
#pragma unroll
      for (int j = 0; j < PASS; j++) {
        const int i = tid + (base + j) * THREADS;
        float ss = 0.f;
        if (base + j < TURNS4 && i < n8) {
          float v[8];
          uint32_t* ow = reinterpret_cast<uint32_t*>(&o[j]);
#pragma unroll
          for (int k = 0; k < 4; k++) {
            v[2 * k] = __uint_as_float(ow[k] << 16);
            v[2 * k + 1] = __uint_as_float(ow[k] & 0xFFFF0000u);
          }
          if (added) {
            v[0] += __uint_as_float(r0[j].x); v[1] += __uint_as_float(r0[j].y);
            v[2] += __uint_as_float(r0[j].z); v[3] += __uint_as_float(r0[j].w);
            v[4] += __uint_as_float(r1[j].x); v[5] += __uint_as_float(r1[j].y);
            v[6] += __uint_as_float(r1[j].z); v[7] += __uint_as_float(r1[j].w);
          }
          if (a.msum != nullptr) {
            v[0] += m0[j].x; v[1] += m0[j].y; v[2] += m0[j].z; v[3] += m0[j].w;
            v[4] += m1[j].x; v[5] += m1[j].y; v[6] += m1[j].z; v[7] += m1[j].w;
          }
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const __nv_bfloat162 p = __floats2bfloat162_rn(v[2 * k], v[2 * k + 1]);
            ow[k] = *reinterpret_cast<const uint32_t*>(&p);
            const float lo = __uint_as_float(ow[k] << 16), hi = __uint_as_float(ow[k] & 0xFFFF0000u);
            ss += lo * lo + hi * hi;
          }
          reinterpret_cast<uint4*>(a.out)[i] = o[j];
        }
        if (a.rstd != nullptr && base + j < TURNS4) {
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
          const int i0 = (tid & ~31) + (base + j) * THREADS;
          if ((tid & 31) == 0 && i0 < n8) rpart[i0 / (H / 8)][(i0 % (H / 8)) / 32] = ss;
        }
      }
    }
    __syncthreads();
    if (a.rstd != nullptr && tid < T) {
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < H / 8 / 32; c++) sum += rpart[tid][c];
      a.rstd[tid] = rsqrtf(sum / (float)H + a.eps);
    }
  } else if (status == ST_ADDED) {
    constexpr int TURNS = (MT * (H / 8) + THREADS - 1) / THREADS;
    const int n8 = (int)tag_rows(tag) * (H / 8);
    uint4 r0[TURNS], r1[TURNS], o[TURNS];
#pragma unroll
    for (int j = 0; j < TURNS; j++) {
      const int i = tid + j * THREADS;
      if (i < n8) {
        r0[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i);
        r1[j] = ld_volatile_u4(res + RES_ROWS + 32 * (size_t)i + 16);
        o[j] = reinterpret_cast<const uint4*>(a.out)[i];
      }
    }
#pragma unroll
    for (int j = 0; j < TURNS; j++) {
      const int i = tid + j * THREADS;
      if (i < n8) {
        const float rv[8] = {__uint_as_float(r0[j].x), __uint_as_float(r0[j].y), __uint_as_float(r0[j].z),
                             __uint_as_float(r0[j].w), __uint_as_float(r1[j].x), __uint_as_float(r1[j].y),
                             __uint_as_float(r1[j].z), __uint_as_float(r1[j].w)};
        uint32_t* ow = reinterpret_cast<uint32_t*>(&o[j]);
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const float lo = __uint_as_float(ow[k] << 16) + rv[2 * k];
          const float hi = __uint_as_float(ow[k] & 0xFFFF0000u) + rv[2 * k + 1];
          const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
          ow[k] = *reinterpret_cast<const uint32_t*>(&p);
        }
        reinterpret_cast<uint4*>(a.out)[i] = o[j];
      }
    }
  }
  __syncthreads();
  if (tid == 0) {                      // the state block by atomics: the batch's blocks end in any order
    // D[jb] = max(this wait's end, D[jb - 1]) + this call's add + kChainGapNs (today's tag copy and launch between two
    // finishes), published once D[jb - 1] is (call jb + 1 waits on it)
    constexpr unsigned long long kChainGapNs = 4000;
    const unsigned long long tw = tw_s, add = globaltimer() - tw + kChainGapNs;
    unsigned long long dprev = 0;
    if (jb > 0)
      while ((dprev = ld_acquire_gpu_u64(ja.jdone + jb - 1)) == 0) {
      }
    st_release_gpu_u64(ja.jdone + jb, max(tw, dprev) + add);
    if (ja.jstatus != nullptr) ja.jstatus[jb] = status;
    atomicExch(&st->status, status);
    const unsigned long long idx = atomicAdd(&st->idx, 1ULL);
    if (status == ST_ADDED) atomicAdd(&st->n_added, 1ULL);
    else if (status == ST_ERROR) atomicAdd(&st->n_error, 1ULL);
    else if (status == ST_EMPTY) atomicAdd(&st->n_empty, 1ULL);
    else if (status == ST_DOWN) atomicAdd(&st->n_down, 1ULL);
    else {
      atomicAdd(&st->n_timeout, 1ULL);
      if (atomicExch(&st->late_tag, tag) != 0) atomicAdd(&st->n_lost, 1ULL);
      atomicExch(&st->late_idx, idx);
    }
    __threadfence();
    if (atomicAdd(ja.jcount, 1u) == (unsigned)(ja.nb - 1)) {   // the last CTA to end: no CTA reads these any more
      for (int j = 0; j < ja.nb; j++) ja.jdone[j] = 0ULL;
      ja.jcount[3] = 0u;
      ja.jcount[0] = 0u;
    }
  }
}

// ---- 1.6, S1 (Fable round 16, 2.3; K31_BAND_QSEND=3): the send's plan before its wait, beside the quantization ----
// The plan reads only the router's ids and weights and the two maps; the rows need the latent down's output. So the
// first NPMAX threads plan before their griddepcontrol.wait (ids and weights through L2, ld.global.cg, so that the
// re-read below cannot come from this SM's L1), then wait, re-read the ids and weights and compare: all equal, the plan
// stands; otherwise they plan again from the re-read values (a block-wide decision; g_s1_replans counts them). Their
// barriers are named (bar 1, NPMAX threads). The other threads wait first and quantize the rows into shared memory in
// variant 1's layout meanwhile. Served flags and stats are written after the wait; then the header and the rows go out
// together (16-byte stores), the fence and the tag, as variant 1. The same plan, bytes and tag as band_qsend
// (tests/test_qsend.py, also with a PDL predecessor that writes the inputs after letting the send start).
__device__ unsigned int g_s1_replans;

__device__ __forceinline__ void s1_bar() { asm volatile("bar.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ int s1_bar_or(int v) {
  int r;
  asm volatile("{\n\t.reg .pred p, q;\n\tsetp.ne.s32 p, %1, 0;\n\tbar.red.or.pred q, 1, 128, p;\n\tselp.s32 %0, 1, 0, q;\n}"
               : "=r"(r) : "r"(v) : "memory");
  return r;
}
static_assert(NPMAX == 128, "S1's named barrier counts NPMAX threads");

struct S1Plan {
  int e[NPMAX], b[NPMAX], f[NPMAX], p[NPMAX];
  float w[NPMAX], sc[NPMAX], k[NPMAX];
  int kp[NPMAX];
  float pr[MT];
  int n_first;
};

// band_qsend_t's plan steps (and B1's prior_places) on the CTA's first NPMAX threads, named barriers
__device__ __forceinline__ void s1_plan(const FusedArgs& a, int NP, S1Plan& P) {
  const int tid = threadIdx.x;
  {
    int e = -1, b = -1;
    float w = 0.f;
    if (tid < NP) {
      e = __ldcg(a.ids + tid);
      w = __ldcg(a.w + tid);
      if (e >= 0 && e < 896 && a.row_map[e] < 0) b = a.band_map[e];
    }
    P.e[tid] = e; P.w[tid] = w; P.b[tid] = b >= 0 ? b : -1;
  }
  s1_bar();
  {
    int first = 0;
    float sc = -INFINITY;
    if (P.b[tid] >= 0) {
      first = 1;
      const int e = P.e[tid];
      for (int j = 0; j < NP; j++)
        if (P.b[j] >= 0 && P.e[j] == e) {
          if (j < tid) first = 0;
          sc = fmaxf(sc, P.w[j]);
        }
    }
    P.f[tid] = first; P.sc[tid] = sc;
  }
  s1_bar();
  {
    int pos = -1;
    if (P.b[tid] >= 0) {
      pos = 0;
      const float sc = P.sc[tid];
      const int e = P.e[tid];
      for (int j = 0; j < NP; j++)
        if (P.f[j] && (P.sc[j] > sc || (P.sc[j] == sc && P.e[j] < e))) pos++;
    }
    P.p[tid] = pos;
  }
  if (tid == 0) {
    int n = 0;
    for (int j = 0; j < NP; j++) n += P.f[j];
    P.n_first = n;
  }
  s1_bar();
  if (a.prior_on) {                    // prior_places with the named barrier
    const int cap = (a.flags >> 16) & 0xFF;
    const int ne = (cap > 0 && cap < NE) ? cap : NE;
    if (tid == 0) {
#pragma unroll
      for (int r = 0; r < MT; r++) P.pr[r] = a.prior[r];
    }
    s1_bar();
    P.k[tid] = bandprior::key(tid, NP, P.e, P.b, P.w, P.pr);
    s1_bar();
    P.kp[tid] = bandprior::kept(tid, NP, P.e, P.b, P.f, P.k, ne);
    s1_bar();
    if (P.b[tid] >= 0) P.p[tid] = bandprior::place(tid, NP, P.e, P.f, P.kp, P.sc, NPMAX);
    s1_bar();
  }
}

// The call's plan and rows: plan threads plan, wait, check (and plan again on a change), write served / stats and the
// header (call_s); the others wait and quantize into rows_s. Ends with a CTA barrier after which every thread has passed
// its griddepcontrol.wait. Returns the call's experts (n_exp, 0: nothing to send).
__device__ __forceinline__ int s1_core(const FusedArgs& a, uint8_t* rows_s, int* call_s) {
  __shared__ S1Plan P;
  __shared__ int n_exp_s;
  const int tid = threadIdx.x, T = min(max(a.T, 1), MT), NP = T * 16;
  if (tid < NPMAX) {
    s1_plan(a, NP, P);                 // before the wait: the inputs as this SM sees them now
    pdl_enter();
    int changed = 0;
    if (tid < NP)
      changed = __ldcg(a.ids + tid) != P.e[tid] || __float_as_int(__ldcg(a.w + tid)) != __float_as_int(P.w[tid]);
    if (s1_bar_or(changed)) {          // the predecessor wrote them after this plan read them: plan again
      if (tid == 0) atomicAdd(&g_s1_replans, 1u);
      s1_plan(a, NP, P);
    }
    const int cap = (a.flags >> 16) & 0xFF;
    const int ne = (cap > 0 && cap < NE) ? cap : NE;
    const int n_exp = min(P.n_first, ne);
    if (a.served != nullptr && tid < NP) a.served[tid] = (P.b[tid] >= 0 && P.p[tid] < ne) ? 1 : 0;
    if (tid == 0 && a.stats != nullptr) {
      int served = 0, past = 0, all = 0;
      for (int j = 0; j < NP; j++) {
        all += P.e[j] >= 0;
        if (P.b[j] >= 0) { if (P.p[j] < ne) served++; else past++; }
      }
      atomicAdd(a.stats + 0, served); atomicAdd(a.stats + 1, past); atomicAdd(a.stats + 2, all);
    }
    call_s[tid] = 0;
    if (tid + NPMAX < CALL_INTS) call_s[tid + NPMAX] = 0;
    s1_bar();
    if (tid == 0) {
      n_exp_s = n_exp;
      call_s[0] = n_exp; call_s[1] = T; call_s[2] = a.flags & 0xFFFF; call_s[3] = a.sf_min;
      call_s[4] = __float_as_int(a.alpha); call_s[5] = __float_as_int(a.beta);
    }
    if (tid < NP && P.b[tid] >= 0 && P.p[tid] < ne) {   // unused slots stay 0: the service checks all 16
      const int p = P.p[tid];
      if (P.f[tid]) call_s[8 + p] = P.b[tid];
      call_s[8 + NE + p * MT + tid / 16] = __float_as_int(P.w[tid]);
    }
  } else {
    pdl_enter();
    for (int blk = tid - NPMAX; blk < T * (H / 32); blk += THREADS - NPMAX) {   // band_qsend_t's quantization
      const int g = blk / (H / 32), b = blk % (H / 32);
      const uint4* xp = reinterpret_cast<const uint4*>(a.x + (size_t)g * H + b * 32);
      float v[32];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const uint4 u = xp[q];
        const uint32_t wd[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int r = 0; r < 4; r++) {
          v[q * 8 + 2 * r] = __uint_as_float(wd[r] << 16);
          v[q * 8 + 2 * r + 1] = __uint_as_float(wd[r] & 0xFFFF0000u);
        }
      }
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i++) amax = fmaxf(amax, fabsf(v[i]));
      const int code = max((int)((__float_as_uint(amax) + 0x1FFFFFu) >> 23) - 8, 0);
      const float inv = __uint_as_float((uint32_t)(254 - code) << 23);
      uint8_t* row = rows_s + (size_t)g * ROW_IN;
      const int k0 = b * 32, base = (k0 / 128) * 128 + ((k0 % 128) / 32) * 8;
#pragma unroll
      for (int h = 0; h < 2; h++)
#pragma unroll
        for (int c = 0; c < 4; c++) {
          uint32_t word = 0;
#pragma unroll
          for (int j = 0; j < 4; j++)
            word |= (uint32_t)__nv_cvt_float_to_fp8(v[16 * h + 4 * c + j] * inv, __NV_SATFINITE, __NV_E4M3) << (8 * j);
          *reinterpret_cast<uint32_t*>(row + base + 32 * c + 4 * h) = word;
        }
      row[H + b] = (uint8_t)code;
    }
  }
  __syncthreads();
  return n_exp_s;
}

// The header and the rows into request slot rq (16-byte stores by every thread), then the system fence (variant 1)
__device__ __forceinline__ void s1_out(uint8_t* rq, const uint8_t* rows_s, const int* call_s, int T) {
  const int tid = threadIdx.x;
  if (tid < CALL_BYTES / 16)
    reinterpret_cast<uint4*>(rq + REQ_CALL)[tid] = reinterpret_cast<const uint4*>(call_s)[tid];
  const int n16 = T * (ROW_IN / 16);
  const uint4* src = reinterpret_cast<const uint4*>(rows_s);
  uint4* dst = reinterpret_cast<uint4*>(rq + REQ_ROWS);
  for (int i = tid; i < n16; i += THREADS) dst[i] = src[i];
  fence_sys();
  __syncthreads();
}

__global__ void __launch_bounds__(THREADS) band_qsend_s1(const FusedArgs a) {
  __shared__ __align__(128) uint8_t rows_s[MT * ROW_IN];
  __shared__ __align__(16) int call_s[CALL_INTS];
  const int T = min(max(a.T, 1), MT);
  const int n_exp = s1_core(a, rows_s, call_s);
  if (n_exp == 0) {                    // nothing goes out; the finish sees tag 0 (status empty)
    if (threadIdx.x == 0) a.st->tag = 0;
    return;
  }
  const unsigned long long seq = a.st->seq + 1;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  s1_out(rq, rows_s, call_s, T);
  if (threadIdx.x == 0) {
    const unsigned long long tag = make_tag(seq, (uint32_t)a.layer, (uint32_t)T);
    st_release_sys_u64(a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT), tag);
    a.st->seq = seq; a.st->tag = tag; a.st->t_pub = globaltimer();
  }
}

// J + S1: the joint send's CTA j as band_qsend_s1 (its call by the entry ticket, before the wait; seq0 after it)
__global__ void __launch_bounds__(THREADS) band_qsend_joint_s1(const JointArgs ja) {
  __shared__ __align__(128) uint8_t rows_s[MT * ROW_IN];
  __shared__ __align__(16) int call_s[CALL_INTS];
  __shared__ int jb_s;
  if (threadIdx.x == 0) jb_s = (int)atomicAdd(ja.jcount + 1, 1u);   // the layer's own words: no predecessor writes them
  __syncthreads();
  const int jb = jb_s;
  const FusedArgs& a = ja.blk[jb];
  const int T = min(max(a.T, 1), MT);
  const int n_exp = s1_core(a, rows_s, call_s);
  const unsigned long long seq0 = ja.blk[0].st->seq;   // after every thread's wait (s1_core's last barrier)
  __syncthreads();                     // every thread has read it before thread 0's end can move it
  if (n_exp == 0) {
    if (threadIdx.x == 0) joint_send_end(ja, jb, seq0, nullptr, 0);
    return;
  }
  const unsigned long long seq = seq0 + 1 + (unsigned long long)jb;
  uint8_t* rq = a.seg + OFF_REQ + (seq % NSLOT) * REQ_BYTES;
  s1_out(rq, rows_s, call_s, T);
  if (threadIdx.x == 0)
    joint_send_end(ja, jb, seq0, a.seg + OFF_DOOR + DOOR_REQ + 8 * (seq % NSLOT), make_tag(seq, (uint32_t)a.layer, (uint32_t)T));
}

// Test-only (tests/test_qsend.py, test_band_joint.py): a PDL predecessor that lets its dependents start at once, then
// waits delay_ns and copies n bytes from src to dst, so a send launched after it plans from what dst held before.
__global__ void s1_test_writer(uint8_t* dst, const uint8_t* src, unsigned long long n, unsigned long long delay_ns) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const unsigned long long t0 = globaltimer();
  while (globaltimer() - t0 < delay_ns) {
  }
  for (unsigned long long i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

int g_pdl = 1;

// One CTA of THREADS, with programmatic stream serialization unless rtxband_fused_pdl(0) turned it off.
int launch_pdl(void (*kernel)(const FusedArgs), const FusedArgs& args, cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(1); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args);
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

// The joint kernels: nb CTAs of THREADS, PDL as launch_pdl's
int launch_joint(void (*kernel)(const JointArgs), const JointArgs& args, cudaStream_t stream) {
  if (args.nb < 1 || args.nb > JMAX) return -1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(args.nb); cfg.blockDim = dim3(THREADS); cfg.dynamicSmemBytes = 0; cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = g_pdl ? 1 : 0;
  const cudaError_t e = cudaLaunchKernelEx(&cfg, kernel, args);
  return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

}  // namespace

extern "C" {

struct RtxBandFused {
  void* seg; void* st;
  const void* ids; const void* w; const void* row_map; const void* band_map;
  const void* x; void* out; void* stats;
  int T, layer, flags, sf_min;
  float alpha, beta;
  unsigned long long timeout_ns;
  void* served;
  const void* msum; void* rstd; float eps;
  float prior[MT]; int prior_on;
};
static_assert(sizeof(RtxBandFused) == sizeof(FusedArgs), "argument block");
static_assert(sizeof(FusedArgs) == 168, "argument block: k31_engine/band.py _Fused has the same 168 bytes");

void rtxband_fused_pdl(int on) { g_pdl = on; }

// B1 (K31_BAND_PRIOR): this build reads prior / prior_on (older builds ignore the fields past eps)
int rtxband_fused_prior(void) { return 1; }

int rtxband_fused_hint(const RtxBandFused* a, void* stream) {
  return launch_pdl(band_plan_hint, *reinterpret_cast<const FusedArgs*>(a), (cudaStream_t)stream);
}

int rtxband_fused_qsend(const RtxBandFused* a, void* stream) {
  return launch_pdl(band_qsend, *reinterpret_cast<const FusedArgs*>(a), (cudaStream_t)stream);
}

// K31_BAND_QSEND (1.5): the send in variant 0 (band_qsend), 1 or 2 (rows through shared memory; band_qsend_t)
int rtxband_fused_qsend_v(const RtxBandFused* a, void* stream, int variant) {
  const FusedArgs& f = *reinterpret_cast<const FusedArgs*>(a);
  if (variant == 1) return launch_pdl(band_qsend_v1, f, (cudaStream_t)stream);
  if (variant == 2) return launch_pdl(band_qsend_v2, f, (cudaStream_t)stream);
  if (variant == 3) return launch_pdl(band_qsend_s1, f, (cudaStream_t)stream);
  return launch_pdl(band_qsend, f, (cudaStream_t)stream);
}

// 1.6, S1: this build has variant 3 (band_qsend_s1 / band_qsend_joint_s1)
int rtxband_fused_s1(void) { return 3; }

// S1 tests: the plans made again after the wait (a predecessor changed the ids or weights), read and cleared
unsigned int rtxband_fused_s1_replans(void) {
  unsigned int v = 0, z = 0;
  if (cudaDeviceSynchronize() != cudaSuccess) return 0xFFFFFFFFu;
  if (cudaMemcpyFromSymbol(&v, g_s1_replans, sizeof(v)) != cudaSuccess) return 0xFFFFFFFFu;
  cudaMemcpyToSymbol(g_s1_replans, &z, sizeof(z));
  return v;
}

// S1 tests: s1_test_writer on one CTA of 512 threads (a plain launch: it is the send's PDL predecessor)
int rtxband_fused_test_writer(void* dst, const void* src, unsigned long long n, unsigned long long delay_ns, void* stream) {
  s1_test_writer<<<1, 512, 0, (cudaStream_t)stream>>>((uint8_t*)dst, (const uint8_t*)src, n, delay_ns);
  return (int)cudaGetLastError();
}

#ifdef K31_QSEND_STAMPS
// test-only builds: copies the stamps ([3][ring][points] uint64, GB300 timer ns; 0 = point not reached) to host and
// clears them; ring and points get the sizes
int rtxband_fused_stamps(void* host, int* ring, int* pts) {
  static unsigned long long zero[3][QS_RING][QS_PTS];
  const unsigned int zn[3] = {0, 0, 0};
  *ring = QS_RING; *pts = QS_PTS;
  cudaError_t e = cudaDeviceSynchronize();
  if (e == cudaSuccess) e = cudaMemcpyFromSymbol(host, g_qs_stamps, sizeof(zero));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_qs_stamps, zero, sizeof(zero));
  if (e == cudaSuccess) e = cudaMemcpyToSymbol(g_qs_next, zn, sizeof(zn));
  return (int)e;
}
#endif

int rtxband_fused_finish(const RtxBandFused* a, void* stream) {
  return launch_pdl(band_finish_bf16, *reinterpret_cast<const FusedArgs*>(a), (cudaStream_t)stream);
}

// 1.6, J: a decode batch's band calls in one send launch and one finish launch (k31_engine/band.py Fused.qsend_joint /
// finish_joint; K31_BAND_J). The argument block: JMAX call blocks as RtxBandFused, then the batch's fields.
struct RtxBandJoint {
  RtxBandFused blk[JMAX];
  int nb, pad0;
  void* jtags; void* jtpub; void* jstatus; void* jcount;
  void* jdone;
};
static_assert(sizeof(RtxBandJoint) == sizeof(JointArgs), "joint argument block");
static_assert(sizeof(JointArgs) == 4 * 168 + 48, "joint argument block: k31_engine/band.py _Joint has the same bytes");

int rtxband_fused_joint(void) { return JMAX; }    // this build has the joint kernels, for up to JMAX blocks

int rtxband_fused_qsend_joint(const RtxBandJoint* a, void* stream, int variant) {
  const JointArgs& j = *reinterpret_cast<const JointArgs*>(a);
  if (variant == 1) return launch_joint(band_qsend_joint<1>, j, (cudaStream_t)stream);
  if (variant == 2) return launch_joint(band_qsend_joint<2>, j, (cudaStream_t)stream);
  if (variant == 3) return launch_joint(band_qsend_joint_s1, j, (cudaStream_t)stream);
  return launch_joint(band_qsend_joint<0>, j, (cudaStream_t)stream);
}

int rtxband_fused_finish_joint(const RtxBandJoint* a, void* stream) {
  return launch_joint(band_finish_joint, *reinterpret_cast<const JointArgs*>(a), (cudaStream_t)stream);
}

}  // extern "C"
