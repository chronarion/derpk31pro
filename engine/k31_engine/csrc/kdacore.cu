// K31_KDA_CORE (docs/decode-kernels.md): a KDA layer's work between its two large projections as one kernel, on the heads
// [h0, h0 + nh): f_b_proj, the short convolution, RecoverSSM's verify on FP32 states, the gated output norm. One block
// of 256 threads per head and request (grid [nh, requests]). The outputs, the rolled convolution state and the verify
// records are what vLLM's four kernels write (w8a16's f_b_proj, _causal_conv1d_update_kernel,
// _kda_recoverssm_verify_kernel, layer_norm_gated_fwd_kernel); the BF16 roundings sit at the same points, the FP32 sums
// run in another, fixed order (no atomics), so every run and both stations give the same bits.
//
// The verify's chunked form (d_t the step's decays, G_t = d_0 .. d_t, P(s,t) = d_(s+1) .. d_t, unit keys k_t, unit
// queries q_t scaled by 1 / sqrt(128)): the state S is only read,
//   w_t = S (G_t k_t),  y_t = S (G_t q_t),  A_ts = k_s . (P(s,t) k_t) (s < t),  B_ts = k_s . (P(s,t) q_t) (s <= t)
//   u_t = beta_t (v_t - w_t - sum_{s<t} A_ts u_s),   o_t = y_t + sum_{s<=t} B_ts u_s
//
// Programmatic dependent launch: everything in_proj does not write (the state, the convolution's history and taps,
// f_b_proj's weights) is loaded before griddepcontrol.wait; o_proj may launch (and prefetch its weights) right after it.
//
// The CPU test builds the same kernel for the host with -DKDACORE_EMU (kdacore_emu.h).
#include <stdint.h>
#if defined(KDACORE_EMU)
#include "kdacore_emu.h"
#else
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdlib.h>
#define KDACORE_SMEM() sm_
#endif

#define DEV __device__ __forceinline__

namespace kdacore {          // (not an anonymous one: nvcc would put a build id into the kernel's name)

constexpr int K = 128;                       // a head's key channels, and its value rows
constexpr int NW = 8, NT = NW * 32;          // warps and threads per block
constexpr int GL = 8;                        // lanes per state row: 16 of its 128 keys each
constexpr int RT = K * GL / NT;              // state rows per thread: 4
#if defined(KDACORE_FINE)
constexpr bool FINE = true;                  // (diagnostics: the time stamps inside the first stage instead)
#else
constexpr bool FINE = false;
#endif

struct KdaArgs {                             // k31_engine/kdacore.py _Args has the same fields
  const uint16_t *p;                         // in_proj's output, BF16 [T][ld]
  const int *qsl;                            // [requests + 1] each request's first row
  const int *slots;                          // [requests * slot_stride] each request's state slot (0: none)
  uint16_t *conv;                            // the convolution states, BF16: [slot * conv_slot + token * conv_tok + channel]
  const float *conv_w;                       // the taps [3 heads K][4]: q's channels, then k's, then v's
  const float *state;                        // the KDA states, FP32: [slot * state_slot + head * K * K + value * K + key]
  const float *a_log, *dt_bias;              // [heads], [heads * K]
  const uint8_t *fb;                         // f_b_proj, W8A16: FP8 E4M3 codes [heads K][128] ...
  const uint16_t *fb_s;                      // ... and BF16 row scales [heads K]
  const float *nw;                           // the output norm's weight [K]
  float *corr;                               // the records, request b's at b * corr_row: u_t [head][q_rec][K] ...
  uint16_t *kg;                              // ... and k_t | raw gate [head][q_rec][2 K], BF16, at b * kg_row
  uint16_t *out;                             // BF16 rows of out_ld: head h0 + i in the columns 128 (i % 8) .. of group i / 8,
                                             // whose rows start out_g elements after the group's before (1,024: plain rows)
  unsigned long long *stamps;                // diagnostics: 8 times (ns) per block, or null: start, launch wait past, the
                                             // rows read, convolved, vectors, dot products, triangular systems, the norm
  // by heads (derpk31duo's docs/kda-heads.md): `out` is a send slot of the lockstep's exchange. A group's 8 heads are a message: the
  // last of its blocks to finish writes the trailer {0, 0, the plan word, seq = tag + 256 * *seq_ctr} behind the group's
  // rows (`payload` bytes, end to end) and rings the group's doorbell. bell null: no message
  uint8_t *bell;                             // group 0's ring-mode channel's doorbell (duolink.h duo_bell, then ring_k
                                             // descriptors); the next group's is bell_stride bytes on
  unsigned long long *ringst;                // device, per group: its rings so far, the proxy's ack as last read
  const unsigned long long *plan, *seq_ctr;
  unsigned *cnt;                             // device, per group: blocks done (0 between calls)
  unsigned *status;                          // the lockstep's status words
  unsigned long long *rstamp;                // diagnostics: the ring's time (ns) on forwards with (*seq_ctr &
  unsigned long long dst_base, timeout_ns;   // stamp_mask) == 0, or null. The slot's offset in the peer's region; how
  long long conv_slot, conv_tok, state_slot, corr_row, kg_row;       // long a ring waits for the proxy
  int ld, out_ld, out_g;
  int cq, ck, cv, cg, cfa, cbeta;            // p's columns: head h0's q, k, v, output gate; f_b_proj's input; beta
  int h0, heads, slot_stride, q_rec;
  unsigned src_off, ring_k, tag, payload;    // the slot's offset in this station's region; descriptors per doorbell
  unsigned bell_stride;
  int f16;                                   // the rows' BF16 values are stored as F16 (what o_proj multiplies)
  unsigned stamp_mask;
  int trig;                                  // where o_proj may launch: 2 at the start, 0 as the wait ends, 1 once the
                                             // rows are read
  int dry;                                   // 1: what follows the wait runs once before it on no rows, storing nothing
                                             // outside, so that its code (about 35 KB, which comes from the HBM in a
                                             // layer, 0.1 us per KB) is there when the rows are
  float lower, eps;                          // the gate's lower bound, the norm's epsilon
};

#if !defined(KDACORE_EMU)
// ------------------------------------------------------------------------------------------------------- scalars
DEV float bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
DEV uint16_t to_bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(uint16_t *)&h;
}
DEV uint16_t to_f16(float f) {
  const __half h = __float2half_rn(f);
  return *(const uint16_t *)&h;
}
// Triton's tl.exp, "/" and tl.sigmoid on FP32 (the stock kernels' instructions)
DEV float t_exp(float x) {
  float r;
  asm("{ .reg .f32 t; mul.f32 t, %1, 0f3FB8AA3B; ex2.approx.ftz.f32 %0, t; }" : "=f"(r) : "f"(x));
  return r;
}
DEV float t_div(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}
DEV float t_rcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV float t_sigmoid(float x) { return t_rcp(1.f + t_exp(-x)); }
DEV float t_rsqrt(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV float t_sqrt(float x) {
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// a pair of FP32 a * b (+ c) in one packed instruction
DEV float2 mul2(float a0, float a1, float b0, float b1) {
  float2 r;
  asm("{ .reg .b64 a, b, d; mov.b64 a, {%2, %3}; mov.b64 b, {%4, %5}; mul.rn.f32x2 d, a, b; mov.b64 {%0, %1}, d; }"
      : "=f"(r.x), "=f"(r.y) : "f"(a0), "f"(a1), "f"(b0), "f"(b1));
  return r;
}
DEV float2 fma2(float a0, float a1, float b0, float b1, float2 c) {
  float2 r;
  asm("{ .reg .b64 a, b, c, d; mov.b64 a, {%2, %3}; mov.b64 b, {%4, %5}; mov.b64 c, {%6, %7}; "
      "fma.rn.f32x2 d, a, b, c; mov.b64 {%0, %1}, d; }"
      : "=f"(r.x), "=f"(r.y) : "f"(a0), "f"(a1), "f"(b0), "f"(b1), "f"(c.x), "f"(c.y));
  return r;
}
#endif
DEV float dot16(const float4 *s, const float4 *k) {
  float2 a = mul2(s[0].x, s[0].y, k[0].x, k[0].y);
  a = fma2(s[0].z, s[0].w, k[0].z, k[0].w, a);
#pragma unroll
  for (int i = 1; i < 4; i++) {
    a = fma2(s[i].x, s[i].y, k[i].x, k[i].y, a);
    a = fma2(s[i].z, s[i].w, k[i].z, k[i].w, a);
  }
  return a.x + a.y;
}
DEV float sum4(const float4 &v) { return (v.x + v.y) + (v.z + v.w); }
// N values per lane, summed over each group of N lanes: lane l ends with value l's sum
template <int N>
DEV float scatter_sum(float *v, int l) {
#pragma unroll
  for (int s = N / 2; s; s >>= 1) {
    const bool up = (l & s) != 0;
#pragma unroll
    for (int i = 0; i < s; i++) {
      const float keep = up ? v[i + s] : v[i], send = up ? v[i] : v[i + s];
      v[i] = keep + __shfl_xor_sync(0xffffffffu, send, s);
    }
  }
  return v[0];
}

#if !defined(KDACORE_EMU)
// -------------------------------------------------------------------------------------------- f_b_proj on tensor cores
typedef uint32_t saddr_t;
DEV saddr_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
// two FP8 E4M3 codes (bits 0-7 and 16-23) as BF16 (exact: the code's exponent and mantissa as a tiny BF16, x 2^120)
DEV uint32_t e4m3x2(uint32_t x) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"((x & 0x007F007Fu) << 4), "r"(0x7B807B80u));
  return r | ((x & 0x00800080u) << 8);
}
DEV void ldm4(uint32_t addr, uint32_t *d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr) : "memory");
}
DEV void ldm2(uint32_t addr, uint32_t *d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
               : "=r"(d[0]), "=r"(d[1]) : "r"(addr) : "memory");
}
DEV void mma_bf16(float *c, const uint32_t *a, const uint32_t *b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

DEV unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
DEV uint32_t used(uint32_t v) {              // v, once it is there
  uint32_t r;
  asm volatile("mov.u32 %0, %1;" : "=r"(r) : "r"(v));
  return r;
}
DEV unsigned long long ld_sys(const void *p) {
  unsigned long long v;
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
DEV void st_sys(void *p, unsigned long long v) {
  asm volatile("st.relaxed.sys.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
// Word mode's ring (duolink.h: bit 31 of ring_k = DUO_RING_WORD, bit 30 = DUO_RING_ASYNC; duok.cu ring_word): one
// 64-bit store rings, {ring number mod 256, bytes / 16, the message's offset in both regions}. Before it the message is
// released at device scope (the NIC reads it through the GPU's bus interface, not from the host), or the word itself
// is an asynchronous release store at system scope.
DEV void ring_word(void *slot, unsigned long long r, unsigned long long len, unsigned long long off, bool as) {
  const unsigned long long w = ((r & 0xffull) << 56) | (((len >> 4) & 0xffffffull) << 32) | (off & 0xffffffffull);
  if (as) {
    asm volatile("st.async.release.sys.global.u64 [%0], %1;" ::"l"(slot), "l"(w) : "memory");
  } else {
    asm volatile("fence.release.gpu;" ::: "memory");
    st_sys(slot, w);
  }
}
DEV void sync_hi() { asm volatile("bar.sync 1, 128;" ::: "memory"); }   // warps 4-7 among themselves
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
#endif
DEV uint2 e4m3x4(uint32_t w) {                // four codes: two BF16 pairs
  return make_uint2(e4m3x2((w & 0xFFu) | ((w & 0xFF00u) << 8)), e4m3x2(((w >> 16) & 0xFFu) | ((w >> 8) & 0xFF0000u)));
}

// The end of group g's message (its last block's thread 0, every row stored): the trailer, the descriptor into slot
// prev % ring_k of the bell's ring, one system fence, the ring (as rtxband_fused.cu's ls_ring and duok.cu's k_x_send_ring)
// (what it reads is loaded when the block starts: plan, step, the rings so far and the proxy's ack as last read)
DEV void ring_bell(const KdaArgs &a, int g, unsigned long long plan, unsigned long long step, unsigned long long prev,
                   unsigned long long acked) {
  const unsigned goff = (unsigned)g * (unsigned)a.out_g * 2u;
  uint8_t *tr = (uint8_t *)a.out + goff + a.payload, *bell = a.bell + (unsigned)g * a.bell_stride;
  st_sys(tr, 0ull);
  st_sys(tr + 8, 0ull);
  st_sys(tr + 16, plan);
  st_sys(tr + 24, (unsigned long long)a.tag + step * 256ull);
  const unsigned long long k = a.ring_k & 0xffffu;   // (bits 31, 30: word mode)
  if (prev + 1 - acked > k) {                // descriptor prev % ring_k may be unread: the proxy's ack (one host read
    unsigned long long ack = ld_sys(bell + 24);                        // per ring_k rings while it keeps up)
    if (prev + 1 - ack > k) {
      atomicAdd(a.status + 4, 1u);           // [4] rings that waited for the proxy
      const unsigned long long t0 = gtime();
      while (prev + 1 - ack > k) {
        if (gtime() - t0 > a.timeout_ns) {
          atomicAdd(a.status + 3, 1u);       // [3] ... and gave up (that ring overwrites)
          break;
        }
        ack = ld_sys(bell + 24);
      }
    }
    a.ringst[2 * g + 1] = ack;
  }
  uint8_t *dd = bell + 64 + (size_t)(prev % k) * 16;
  if (a.ring_k & 0x80000000u) {                // word mode: one store rings (a.dst_base = a.src_off)
    ring_word(dd, prev + 1, a.payload + 32u, a.src_off + goff, (a.ring_k & 0x40000000u) != 0u);
  } else {
    st_sys(dd, (unsigned long long)(a.payload + 32u) | ((unsigned long long)(a.src_off + goff) << 32));
    st_sys(dd + 8, a.dst_base + goff);
    __threadfence_system();                    // the message and the descriptor before the ring
    st_sys(bell, prev + 1);
  }
  a.ringst[2 * g] = prev + 1;
  if (a.rstamp != nullptr && (step & a.stamp_mask) == 0ull) *a.rstamp = gtime();
}

// the pair sums' order: A_ts (s < t), then B_ts (s <= t)
template <int Q> DEV int ia(int t, int s) { return t * (t - 1) / 2 + s; }
template <int Q> DEV int ib(int t, int s) { return Q * (Q - 1) / 2 + t * (t + 1) / 2 + s; }

template <int Q>
struct Sm {
  static constexpr int NP = (Q * Q + 31) / 32;        // rounds of 32 pair sums
  __align__(16) uint16_t fbw[K][128];                 // f_b_proj's rows of this head, BF16
  __align__(16) uint16_t fa[8][128];                  // its input rows
  __align__(16) float vec[Q][2][K];                   // G_t k_t, G_t q_t (before the norms' scales)
  __align__(16) float sq[Q][NW];                      // sums of o_t^2, per warp
  __align__(16) float nrm[16][4];                     // sums of q_t^2 (0 .. Q - 1) and k_t^2 (Q .. 2 Q - 1), per warp
  __align__(16) float prt[32 * NP][4];                // the pair sums, per warp
  float vv[Q][K];                                     // v_t
  float rg[Q][K];                                     // the raw gates
  float os[Q][K];                                     // o_t, BF16-rounded
  float coef[32 * NP];                                // the pair sums
  float isc[16];                                      // 1 / |q_t| / sqrt(128), then 1 / |k_t|
  float bet[8];
};

// Q: the most rows a request verifies. The block's warps 0-3 (lo) take the head's 128 channels of q and k, then the
// decays, the vectors and the pair sums; warps 4-7 (hi) take f_b_proj, v, the output gate, and at the end the norm
// SHARE: how many blocks fit on an SM at once. One takes about 185 registers a thread, an SM has room for 256 threads of them;
// with more blocks than SMs (four conversations and more: 48 heads each), two of 128 registers, which costs the compiler
// next to nothing
template <int Q, int SHARE>
__global__ void __launch_bounds__(NT, SHARE) k_kda_core(const KdaArgs a) {
#if !defined(KDACORE_EMU)
  extern __shared__ __align__(128) uint8_t sm_[];
#endif
  Sm<Q> &sm = *reinterpret_cast<Sm<Q> *>(KDACORE_SMEM());
  constexpr int NP = Sm<Q>::NP;
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int hl = blockIdx.x, b = blockIdx.y, h = a.h0 + hl, dim = a.heads * K;
  const int c = tid & (K - 1);                         // this thread's channel
  const bool hi = tid >= K;
  // ------------------------------------------------------------ before the wait: what in_proj does not write
  unsigned long long *stp = a.stamps != nullptr && c == 0 ? a.stamps + ((size_t)b * gridDim.x + hl) * 8 : nullptr;
  // (thread 128 takes the last stamp, thread 0 the others)
  unsigned long long *stq = hi ? stp : nullptr;
  if (hi) stp = nullptr;
  unsigned long long m_plan = 0, m_step = 0, m_prev = 0, m_ack = 0;      // (by heads: thread 0 may send the message)
  if (a.bell != nullptr && tid == 0) {
    m_plan = *(const volatile unsigned long long *)a.plan;
    m_step = *(const volatile unsigned long long *)a.seq_ctr;
    m_prev = *(const volatile unsigned long long *)(a.ringst + 2 * (hl >> 3));
    m_ack = *(const volatile unsigned long long *)(a.ringst + 2 * (hl >> 3) + 1);
  }
  if (stp) stp[0] = gtime();
  if (a.trig == 2) pdl_launch();
  // first everything whose address is known: f_b_proj's rows of the head, 16 codes per uint4; hi: the scales of the
  // rows a lane's accumulators hold; the convolution's taps, lo q's and k's channel c, hi v's; the gate's bias or the
  // norm's weight; the request's slot and rows. (A thread stops at the first use of a load that is still under way.)
  uint4 fw[4];
#pragma unroll
  for (int u = 0; u < 4; u++) fw[u] = ((const uint4 *)a.fb)[(size_t)h * K * 8 + tid + u * NT];
  const int hw = wid - 4;
  uint16_t sb[4];
#pragma unroll
  for (int i = 0; i < 4; i++) sb[i] = hi ? a.fb_s[h * K + hw * 32 + i * 8 + (lane >> 2)] : (uint16_t)0;
  const int ns = hi ? 1 : 2, sec0 = hi ? 2 : 0;
  float4 tp[2];
#pragma unroll
  for (int i = 0; i < 2; i++)
    tp[i] = i < ns ? ((const float4 *)a.conv_w)[(long long)(sec0 + i) * dim + h * K + c] : make_float4(0.f, 0.f, 0.f, 0.f);
  const float bw = hi ? a.nw[c] : a.dt_bias[h * K + c];       // hi: the norm's weight; lo: the gate's bias
  const float al = a.a_log[h];
  const int slot = a.slots[b * a.slot_stride], bos = a.qsl[b], eos = a.qsl[b + 1];
  // f_b_proj's codes to BF16 in shared memory (meanwhile the slot arrives)
#pragma unroll
  for (int u = 0; u < 4; u++) {
    const int idx = tid + u * NT;
    const uint32_t w4[4] = {fw[u].x, fw[u].y, fw[u].z, fw[u].w};
    uint2 p4[4];
#pragma unroll
    for (int e = 0; e < 4; e++) p4[e] = e4m3x4(w4[e]);
    uint16_t *dst = &sm.fbw[idx >> 3][(idx & 7) * 16];
    *(uint4 *)dst = make_uint4(p4[0].x, p4[0].y, p4[1].x, p4[1].y);
    *(uint4 *)(dst + 8) = make_uint4(p4[2].x, p4[2].y, p4[3].x, p4[3].y);
  }
  const int ql = min(eos - bos, Q);
  const bool valid = slot > 0 && ql > 0;
  // the convolution's history (3 tokens), needed first; then this thread's state: rows grp * RT + j, keys 32 m + 4 l ..
  // 32 m + 4 l + 3
  uint16_t *cs = a.conv + (long long)slot * a.conv_slot + h * K + c;
  uint16_t hst[2][3];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 3; j++)
      hst[i][j] = i < ns ? cs[j * a.conv_tok + (long long)(sec0 + i) * dim] : (uint16_t)0;
  const int grp = tid / GL, l = tid % GL;
  float4 S[RT][4];
  {
    const float4 *sp = (const float4 *)(a.state + (long long)slot * a.state_slot + (long long)h * K * K);
#pragma unroll
    for (int j = 0; j < RT; j++)
#pragma unroll
      for (int m = 0; m < 4; m++) S[j][m] = sp[(grp * RT + j) * 32 + m * GL + l];
  }
  __syncthreads();                                     // (fbw is complete)
  unsigned long long *const stp_ = stp, *const stq_ = stq;
#pragma unroll 1
  for (int pass = a.dry ? 0 : 1; pass < 2; pass++) {
  const bool real = pass != 0;
  stp = real ? stp_ : nullptr;
  stq = real ? stq_ : nullptr;
  // ------------------------------------------------------------------------------------------ in_proj has ended
  if (real) pdl_wait();
  if (a.trig == 0 && real) pdl_launch();
  if (stp) stp[1] = gtime();
  // every load of in_proj's rows first: lo q and k, hi v and the output gate; hi f_b_proj's input; the betas
  const uint16_t *pr = a.p + (long long)bos * a.ld;
  const int col0 = (hi ? a.cv : a.cq) + hl * K + c, col1 = (hi ? a.cg : a.ck) + hl * K + c;
  uint16_t xi[2][Q];
#pragma unroll
  for (int t = 0; t < Q; t++) {
    xi[0][t] = xi[1][t] = 0;
    if (t < ql && real) {
      xi[0][t] = pr[(long long)t * a.ld + col0];
      xi[1][t] = pr[(long long)t * a.ld + col1];
    }
  }
  uint4 faw = make_uint4(0u, 0u, 0u, 0u);
  uint16_t be = 0;
  if (hi) {
    if ((c >> 4) < ql && real) faw = *(const uint4 *)(pr + (long long)(c >> 4) * a.ld + a.cfa + (c & 15) * 8);
  } else if (tid < ql && real) {
    be = pr[(long long)tid * a.ld + a.cbeta + hl];
  }
  if (stp) {
    const uint32_t there = used((uint32_t)xi[0][0] + xi[1][Q - 1] + be);        // (after the loads)
    stp[2] = gtime() + (there >> 31);
  }
  const float A = t_exp(al);
  float yv[2][Q];                                      // lo: q_t, k_t; hi: v_t, the output gate times the norm's weight
  float *cr = a.corr + (long long)b * a.corr_row + (long long)h * a.q_rec * K;
  uint16_t *kr = a.kg + (long long)b * a.kg_row + (long long)h * a.q_rec * 2 * K;
  if (a.trig == 1 && tid == 0 && real) {               // (o_proj's loads do not delay the rows')
    if (used((uint32_t)xi[0][0] + xi[1][Q - 1] + be) < 0xFFFFFFFFu) pdl_launch();
  }
  // 1. f_b_proj (hi): the head's 128 rows, 32 per warp, for the 8 token columns
  if (hi) {
    *(uint4 *)&sm.fa[c >> 4][(c & 15) * 8] = faw;
    sync_hi();
    float cc[2][4];
#pragma unroll
    for (int e = 0; e < 8; e++) cc[e >> 2][e & 3] = 0.f;
    const int m = lane >> 3, r = lane & 7;
#pragma unroll
    for (int ks = 0; ks < 8; ks++) {
      uint32_t fb_[2];
      ldm2(smem_u32(&sm.fa[r][ks * 16 + ((m & 1) ? 8 : 0)]), fb_);
#pragma unroll
      for (int r2 = 0; r2 < 2; r2++) {
        uint32_t fa_[4];
        ldm4(smem_u32(&sm.fbw[hw * 32 + r2 * 16 + r + ((m & 1) ? 8 : 0)][ks * 16 + ((m & 2) ? 8 : 0)]), fa_);
        mma_bf16(cc[r2], fa_, fb_);
      }
    }
#pragma unroll
    for (int e = 0; e < 8; e++) {
      const int t = (lane & 3) * 2 + (e & 1), row = hw * 32 + (e >> 1) * 8 + (lane >> 2);
      if (t < Q) {
        const uint16_t g = to_bf(cc[e >> 2][e & 3] * bf(sb[e >> 1]));
        sm.rg[t][row] = bf(g);
        if (valid && t < ql && real) kr[t * 2 * K + K + row] = g;
      }
    }
#pragma unroll
    for (int t = 0; t < Q; t++) yv[1][t] = bw * t_sigmoid(bf(xi[1][t]));
  } else if (tid < Q) {
    sm.bet[tid] = tid < ql ? t_sigmoid(bf(be)) : 0.f;
  }
  // 2. the convolution and SiLU, rounded to BF16; the state rolls by one token and takes the rows
#pragma unroll
  for (int i = 0; i < 2; i++) {
    if (i >= ns) break;
    float win[Q + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) win[j] = bf(hst[i][j]);
#pragma unroll
    for (int t = 0; t < Q; t++) {
      win[3 + t] = bf(xi[i][t]);
      float acc = win[t] * tp[i].x;
      acc = fmaf(win[t + 1], tp[i].y, acc);
      acc = fmaf(win[t + 2], tp[i].z, acc);
      acc = fmaf(win[t + 3], tp[i].w, acc);
      yv[i][t] = bf(to_bf(acc * t_rcp(1.f + t_exp(-acc))));
    }
    if (FINE && stp && i == 1) stp[3] = gtime() + (used(__float_as_uint(yv[1][Q - 1])) >> 31);
    if (valid && real) {
      const long long ch = (long long)(sec0 + i) * dim;
      cs[ch] = hst[i][1];
      cs[a.conv_tok + ch] = hst[i][2];
#pragma unroll
      for (int t = 0; t < Q; t++)
        if (t < ql) cs[(2 + t) * a.conv_tok + ch] = xi[i][t];
    }
  }
  if (FINE && stp) stp[4] = gtime();
  if (hi) {
#pragma unroll
    for (int t = 0; t < Q; t++) sm.vv[t][c] = yv[0][t];
  } else {
    float n[16];
#pragma unroll
    for (int i = 0; i < 16; i++) n[i] = i < 2 * Q ? yv[i / Q][i % Q] * yv[i / Q][i % Q] : 0.f;
    float nn = scatter_sum<16>(n, lane & 15);
    nn += __shfl_xor_sync(0xffffffffu, nn, 16);
    if (lane < 2 * Q) sm.nrm[lane][wid] = nn;
#pragma unroll
    for (int t = 0; t < Q; t++)
      if (valid && t < ql && real) kr[t * 2 * K + c] = to_bf(yv[1][t]);   // (exact: a BF16 value)
  }
  if (stp) stp[FINE ? 5 : 3] = gtime();
  if (FINE && stq) stq[7] = gtime();
  __syncthreads();
  if (FINE && stp) stp[6] = gtime();
  // 3. lo: the decays, what the state is multiplied with, the pair products. hi: the norms' scales
  if (!hi) {
    float ps[Q], pv[32 * NP], gm = 1.f;
#pragma unroll
    for (int i = 0; i < 32 * NP; i++) pv[i] = 0.f;
#pragma unroll
    for (int t = 0; t < Q; t++) {
      const float d = t_exp(a.lower * t_sigmoid(A * (sm.rg[t][c] + bw)));
      gm *= d;
      sm.vec[t][0][c] = gm * yv[1][t];
      sm.vec[t][1][c] = gm * yv[0][t];
#pragma unroll
      for (int s = 0; s < t; s++) {
        ps[s] *= d;
        const float w = yv[1][s] * ps[s];
        pv[ia<Q>(t, s)] = w * yv[1][t];
        pv[ib<Q>(t, s)] = w * yv[0][t];
      }
      ps[t] = 1.f;
      pv[ib<Q>(t, t)] = yv[1][t] * yv[0][t];
    }
#pragma unroll
    for (int n = 0; n < NP; n++) sm.prt[n * 32 + lane][wid] = scatter_sum<32>(pv + n * 32, lane);
  } else if (c < 2 * Q) {
    sm.isc[c] = t_rsqrt(sum4(*(const float4 *)sm.nrm[c]) + 1e-6f) * (c < Q ? 0.08838834764831845f : 1.f);
  }
  __syncthreads();
  if (!FINE && stp) stp[4] = gtime();
  // 4. the state's rows against the vectors: 4 rows x 16 keys per thread, summed over a row's 8 lanes; lanes 2 j and
  //    2 j + 1 of a group end with row j's w_t and y_t
  if (tid < 32 * NP) sm.coef[tid] = sum4(*(const float4 *)sm.prt[tid]);
  float z[Q];
#pragma unroll
  for (int t = 0; t < Q; t++) {
    float4 kv[4], qv[4];
#pragma unroll
    for (int m = 0; m < 4; m++) {
      kv[m] = *(const float4 *)&sm.vec[t][0][m * 4 * GL + 4 * l];
      qv[m] = *(const float4 *)&sm.vec[t][1][m * 4 * GL + 4 * l];
    }
    float v[2 * RT];
#pragma unroll
    for (int j = 0; j < RT; j++) {
      v[2 * j] = dot16(S[j], kv);
      v[2 * j + 1] = dot16(S[j], qv);
    }
    z[t] = scatter_sum<2 * RT>(v, l);
  }
  if (!FINE && stp) stp[5] = gtime();
  __syncthreads();
  // 5. each row's triangular system (even lanes), its outputs (odd lanes); u_t times 1 / |k_t| in ku
  const int row = grp * RT + (l >> 1);
  const bool odd = (l & 1) != 0;
  float u[Q], ku[Q];
#pragma unroll
  for (int t = 0; t < Q; t++) {
    float acc = z[t];
#pragma unroll
    for (int s = 0; s < t; s++) acc = fmaf(sm.coef[ia<Q>(t, s)], ku[s], acc);
    u[t] = sm.bet[t] * fmaf(-sm.isc[Q + t], acc, sm.vv[t][row]);
    ku[t] = sm.isc[Q + t] * u[t];
  }
  if (valid && !odd && real) {
#pragma unroll
    for (int t = 0; t < Q; t++)
      if (t < ql) cr[t * K + row] = u[t];
  }
  float oo[8];
#pragma unroll
  for (int t = 0; t < 8; t++) oo[t] = 0.f;
#pragma unroll
  for (int t = 0; t < Q; t++) ku[t] = __shfl_xor_sync(0xffffffffu, ku[t], 1);   // (odd lanes: their row's)
#pragma unroll
  for (int t = 0; t < Q; t++) {
    float o = z[t];
#pragma unroll
    for (int s = 0; s <= t; s++) o = fmaf(sm.coef[ib<Q>(t, s)], ku[s], o);
    o = bf(to_bf(sm.isc[t] * o));
    if (odd) sm.os[t][row] = o;
    oo[t] = odd ? o * o : 0.f;
  }
  {
    float s = scatter_sum<8>(oo, lane & 7);
    s += __shfl_xor_sync(0xffffffffu, s, 8);
    s += __shfl_xor_sync(0xffffffffu, s, 16);
    if (lane < Q) sm.sq[lane][wid] = s;
  }
  __syncthreads();
  if (!FINE && stp) stp[6] = gtime();
  // 6. the gated norm
  if (hi) {
#pragma unroll
    for (int t = 0; t < Q; t++) {
      if (t < ql && real) {
        const float sum = sum4(*(const float4 *)&sm.sq[t][0]) + sum4(*(const float4 *)&sm.sq[t][4]);
        const float y = sm.os[t][c] * t_rsqrt(sum * (1.f / K) + a.eps) * yv[1][t];
        a.out[(hl >> 3) * a.out_g + (long long)(bos + t) * a.out_ld + (hl & 7) * K + c] =
            !valid ? (uint16_t)0 : a.f16 ? to_f16(bf(to_bf(y))) : to_bf(y);
      }
    }
  }
  if (!FINE && stq) stq[7] = gtime();
  if (!real) __syncthreads();                           // (the dry pass's end)
  if (a.bell != nullptr && real) {                      // by heads: the last block of a group to finish sends its rows
    __syncthreads();                                    // (every thread's rows before the count)
    if (tid == 0) {
      __threadfence();
      const int g = hl >> 3;
      if (atomicAdd(a.cnt + g, 1u) == (unsigned)(8 * gridDim.y) - 1u) {
        a.cnt[g] = 0u;
        __threadfence();
        ring_bell(a, g, m_plan, m_step, m_prev, m_ack);
      }
    }
  }
  }
}

#if defined(KDACORE_EMU)
struct EmuRun { const KdaArgs *a; int q; };
void emu_body(void *p) {
  const EmuRun *r = (const EmuRun *)p;
  if (r->q <= 3) k_kda_core<3, 1>(*r->a);
  else if (r->q <= 5) k_kda_core<5, 1>(*r->a);
  else k_kda_core<8, 1>(*r->a);
}
#else
constexpr int SMS = 152;
template <int Q, int SHARE>
int launch(cudaStream_t st, const KdaArgs *a, int nh, int nb, int pdl) {
  const int smem = (int)sizeof(Sm<Q>);
  cudaError_t e = cudaFuncSetAttribute(k_kda_core<Q, SHARE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e != cudaSuccess) return (int)e;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.gridDim = dim3(nh, nb);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = (size_t)smem;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = pdl ? 1 : 0;
  return (int)cudaLaunchKernelEx(&cfg, k_kda_core<Q, SHARE>, *a);
}
#endif

}  // namespace kdacore

using namespace kdacore;

extern "C" {

int kdacore_args_size(void) { return (int)sizeof(KdaArgs); }

// K31_CARVEOUT: the share (%) of an SM's 256 KB asked for as shared memory (a block joins an SM only if the split that
// the SM has suits its kernel)
int kdacore_carveout(int pct) {
#if defined(KDACORE_EMU)
  return 0;
#else
  cudaError_t e = cudaSuccess;
  auto set = [&](auto kfn) {
    const cudaError_t r = cudaFuncSetAttribute(kfn, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    if (e == cudaSuccess) e = r;
  };
  set(k_kda_core<5, 1>); set(k_kda_core<8, 1>); set(k_kda_core<3, 2>); set(k_kda_core<5, 2>);
  return (int)e;
#endif
}

// the heads [a->h0, a->h0 + nh) of nb requests of at most q rows each (q <= 8), on `stream`
int kdacore_launch(void *stream, const void *args, int nh, int nb, int q, int pdl) {
  const KdaArgs *a = (const KdaArgs *)args;
  if (nh < 1 || nb < 1 || q < 1 || q > 8 || a->h0 < 0 || a->h0 + nh > a->heads || (a->bell != nullptr && nh % 8 != 0))
    return 1;                                                        // cudaErrorInvalidValue
#if defined(KDACORE_EMU)
  EmuRun r{a, q};
  gridDim.x = nh;
  gridDim.y = nb;
  for (int b = 0; b < nb; b++)
    for (int h = 0; h < nh; h++) {
      blockIdx.x = h;
      blockIdx.y = b;
      if (!kda_emu::run_block(NT, q <= 3 ? sizeof(Sm<3>) : q <= 5 ? sizeof(Sm<5>) : sizeof(Sm<8>), emu_body, &r)) return 2;
    }
  return 0;
#else
  const cudaStream_t st = (cudaStream_t)stream;
  static const bool share = [] {                                     // (K31_KDA_SHARE=0: one block an SM, as ever)
    const char *v = getenv("K31_KDA_SHARE");
    return v == nullptr || v[0] != '0';
  }();
  if (share && nh * nb > SMS && q <= 5) return q <= 3 ? launch<3, 2>(st, a, nh, nb, pdl) : launch<5, 2>(st, a, nh, nb, pdl);
  if (q <= 5) return launch<5, 1>(st, a, nh, nb, pdl);
  return launch<8, 1>(st, a, nh, nb, pdl);
#endif
}

}  // extern "C"
