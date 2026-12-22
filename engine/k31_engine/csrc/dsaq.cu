// K31_DSA_CHAIN parts Q and X (docs/decode-kernels.md): a DSA layer's decode query as two kernels, both straight from qkv_a's
// output rows (1 to 8 tokens; more: a launch for every 8).
//
//   k_dsa_query (Q)  the q_a RMSNorm, q_b (int8, 18,432 x 1,536), the absorption of each head's 128 no-position columns
//                    into W_UK (BF16, 128 x 512), the E4M3 query rows, and the tokens' rows of the MLA cache (kv_a
//                    RMSNorm, E4M3). A cluster of 3 blocks per head: block r computes q_b's rows 64 r .. 64 r + 63,
//                    the cluster exchanges the 128 no-position columns, each block absorbs a third of the latent.
//   k_dsa_index (X)  the q_a RMSNorm, wq (int8, 4,096 x 1,536), the indexer's E4M3 query with a power-of-two scale per
//                    head folded into its head weight, and the index keys' insert. A cluster of 4 blocks per head:
//                    2 halves of its 128 rows x 2 halves of the 1,536 inputs.
//
// The GEMV is dense_i8.cu's (Hecate's: int8 codes in mma.sync fragment order, a float32 scale per row, FP16 inputs), the
// weights prefetched into registers before the programmatic-launch wait; the normalized inputs are kept in shared
// memory. The other arithmetic is vLLM's: its rms_norm, MlaAbsorb, DsaIndex (specialized_decode/cutedsl in the
// kimi-k31 image). Every sum runs in a fixed order.
#include <stdint.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#define DEV __device__ __forceinline__

namespace dsaq {

constexpr int KQ = 1536, NW = 8, NT = NW * 32, SPW = 4, ROWS = 16 * SPW;      // q_a's width; 64 output rows per block
constexpr int MAXT = 8;                        // most tokens (a warp's rows of lanes). The kernels' MT, 6 or 8: the rows of
                                               // lanes past MT idle; up to 6, two blocks of k_dsa_query and one of
                                               // k_dsa_index share a processor

// --------------------------------------------------------------------------------------------------------- primitives
DEV uint32_t smem(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV float bf(uint32_t b) { return __uint_as_float(b << 16); }
DEV uint16_t to_bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *(uint16_t *)&h;
}
DEV float rbf(float f) { return bf(to_bf(f)); }                               // rounded to BF16
DEV uint8_t fp8(float f) { return __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3); }
DEV void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mma_bf16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void ldm4(uint32_t addr, uint32_t *d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr) : "memory");
}
DEV void ldm4t(uint32_t addr, uint32_t *d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr) : "memory");
}
// 4 int8 codes -> (b0, b2) and (b1, b3) as f16x2, minus 128 (dense_i8.cu's dec_i8)
DEV void dec_i8(uint32_t w, uint32_t *a) {
  uint32_t h0, h1;
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h0) : "r"(w));
  asm("lop3.b32 %0, %1, 0x00ff00ff, 0x64006400, 0xea;" : "=r"(h1) : "r"(w >> 8));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[0]) : "r"(h0), "r"(0x64806480u));
  asm("sub.f16x2 %0, %1, %2;" : "=r"(a[1]) : "r"(h1), "r"(0x64806480u));
}
// vLLM's rms_norm factor: rsqrt(sum / n + eps), an IEEE division
DEV float rms(float sum, float n, float eps) {
  float m, r;
  asm("div.rn.f32 %0, %1, %2;" : "=f"(m) : "f"(sum), "f"(n));
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(m + eps));
  return r;
}
DEV float pow2_ceil(float v) {                 // 2^ceil(log2 v) of a positive normal FP32
  const uint32_t b = __float_as_uint(v);
  return __uint_as_float(((b >> 23) + ((b & 0x7FFFFFu) != 0u)) << 23);
}
DEV float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
DEV void pdl_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV uint32_t peer(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
DEV float peer_f32(uint32_t addr) {
  float r;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(r) : "r"(addr) : "memory");
  return r;
}
DEV void mbar_init(uint32_t b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory"); }
DEV void mbar_expect_arrive(uint32_t b, uint32_t bytes) {
  asm volatile("{ .reg .b64 s; mbarrier.arrive.expect_tx.shared::cta.b64 s, [%0], %1; }" ::"r"(b), "r"(bytes) : "memory");
}
constexpr int SPINS = 1 << 20;                 // a wait gives up rather than hang the GPU (a try itself sleeps)
DEV void mbar_wait(uint32_t b) {
  uint32_t ok = 0;
  for (int i = 0; i < SPINS && !ok; i++)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; "
                 "selp.b32 %0, 1, 0, p; }" : "=r"(ok) : "r"(b) : "memory");
}
DEV void bulk(uint32_t dst, const void *src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void push16(uint32_t dst, const uint4 v, uint32_t bar) {
  asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1,%2,%3,%4}, [%5];"
               ::"r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "r"(bar) : "memory");
}

// ------------------------------------------------------------------------- the normalized inputs, in shared memory
// 32 threads per token (token = lane / 4; 8 warps x 4 lanes), 48 of its 1,536 values each; FP16 in xs [8][kn], the
// inputs k0 .. k0 + kn - 1 (kn 1,536 or 768). p: BF16 [T][ld]. gs: the norm's weight, in shared memory by the first
// barrier here.
template <int KN, int MT>
DEV void norm_rows(const uint16_t *p, int ld, int T, const uint16_t *gs, float eps, int k0, uint16_t *xs,
                   float (*nrm)[MT]) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, t = lane >> 2, c = (wid * 4 + (lane & 3)) * 48;
  const bool live = t < T;
  uint4 v[6];
#pragma unroll
  for (int u = 0; u < 6; u++) v[u] = live ? ((const uint4 *)(p + (long long)t * ld + c))[u] : make_uint4(0u, 0u, 0u, 0u);
  float ss = 0.f;
#pragma unroll
  for (int u = 0; u < 6; u++) {
    const uint32_t w[4] = {v[u].x, v[u].y, v[u].z, v[u].w};
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float a = bf(w[i] & 0xFFFFu), b = bf(w[i] >> 16);
      ss = fmaf(a, a, ss);
      ss = fmaf(b, b, ss);
    }
    const int k = c + 8 * u;                   // (the rows wait for their factor in shared memory, not in registers)
    if (t < MT && (KN == KQ || (k >= k0 && k < k0 + KN))) *(uint4 *)&xs[t * KN + (k - k0)] = v[u];
  }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  if ((lane & 3) == 0 && t < MT) nrm[wid][t] = ss;
  __syncthreads();
  float rr = 0.f;
  if (live) {
    float tot = nrm[0][t];
#pragma unroll
    for (int w = 1; w < NW; w++) tot += nrm[w][t];
    rr = rms(tot, (float)KQ, eps);
  }
#pragma unroll
  for (int u = 0; u < 6; u++) {
    const int k = c + 8 * u;
    if (t < MT && (KN == KQ || (k >= k0 && k < k0 + KN))) {
      uint4 *px = (uint4 *)&xs[t * KN + (k - k0)];
      const uint4 x = *px, g = *(const uint4 *)&gs[k];
      const uint32_t w[4] = {x.x, x.y, x.z, x.w}, gw[4] = {g.x, g.y, g.z, g.w};
      uint32_t o[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float a = rbf(bf(w[i] & 0xFFFFu) * rr * bf(gw[i] & 0xFFFFu));
        const float b = rbf(bf(w[i] >> 16) * rr * bf(gw[i] >> 16));
        const half2 h = __floats2half2_rn(a, b);
        o[i] = *(const uint32_t *)&h;
      }
      *px = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
  __syncthreads();
}

// ------------------------------------------------------------------------------------------------- the int8 GEMV
// This warp's share of a block's 64 rows x KN inputs: the weights' k-blocks (32 inputs each) wid * per .. + per - 1 of
// the KN / 32, the first PD of them fetched by gemv_fetch before the wait.
template <int PD>
struct Ring { uint4 w[PD][SPW]; };

template <int PD>
DEV void gemv_fetch(const uint4 *wp, Ring<PD> &r) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int i = 0; i < PD; i++)
#pragma unroll
    for (int s = 0; s < SPW; s++) r.w[i][s] = __ldg(wp + (i * SPW + s) * 32 + lane);
}

template <int PD, int PER, int KN, int MT>
DEV void gemv(const uint4 *wp, Ring<PD> &r, const uint16_t *xs, int kb0, float (*c)[4]) {
  const int lane = threadIdx.x & 31, t = lane >> 2, kq = (lane & 3) * 2;
#pragma unroll
  for (int j = 0; j < PER; j++) {
    const uint32_t *x = (const uint32_t *)&xs[t * KN + (kb0 + j) * 32 + kq];
    uint32_t b[4] = {0u, 0u, 0u, 0u};                         // inputs kq, 8 + kq, 16 + kq, 24 + kq (pairs)
    if (t < MT) {
      b[0] = x[0];
      b[1] = x[4];
      b[2] = x[8];
      b[3] = x[12];
    }
#pragma unroll
    for (int s = 0; s < SPW; s++) {
      const uint4 q = r.w[j % PD][s];
      const uint32_t ww[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int h = 0; h < 2; h++) {
        uint32_t a[4];
        dec_i8(ww[2 * h], a);
        dec_i8(ww[2 * h + 1], a + 2);
        mma16816(c[s], a, b[2 * h], b[2 * h + 1]);
      }
      if (j + PD < PER) r.w[j % PD][s] = __ldg(wp + ((j + PD) * SPW + s) * 32 + lane);
    }
  }
}
// the accumulators summed over the block's warps into part[SPW * 4 * 32] (dense_i8.cu's order); ends synchronized
DEV void block_sum(float (*c)[4], float (*red)[SPW * 4][32], float *part) {
  const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
  for (int s = 0; s < SPW; s++)
#pragma unroll
    for (int e = 0; e < 4; e++) red[wid][s * 4 + e][lane] = c[s][e];
  __syncthreads();
#pragma unroll
  for (int u = 0; u < 2; u++) {                // (512 = 2 x 256 threads)
    const int i = threadIdx.x + u * NT;
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < NW; w++) v += red[w][i / 32][i % 32];
    part[i] = v;
  }
  __syncthreads();
}
// part's index -> (row of the block's 64, token)
DEV void part_index(int i, int &row, int &tok) {
  const int q = i / 32, l = i % 32, s = q / 4, e = q % 4;
  row = s * 16 + l / 4 + (e >= 2 ? 8 : 0);
  tok = (l % 4) * 2 + (e & 1);
}

// ================================================================================================== Q: the query
struct QryArgs {                               // k31_engine/dsaq.py _Qry has the same fields
  const uint4 *w;                              // q_b's packed int8 codes [288 groups of 64 rows][48][4][32]
  const float *scale;                          // [18432]
  const uint16_t *p;                           // qkv_a's rows, BF16 [T][ld]: q_a 1536 | kv_a 512 | k_pe 64
  const uint16_t *gq, *gkv;                    // the two norms' weights, BF16
  const uint16_t *uk;                          // W_UK, BF16 [head: uk_head apart][128][512]
  uint8_t *query;                              // E4M3 [T][q_heads][576]
  uint8_t *kv;                                 // the MLA cache: [block: kv_block bytes apart][page tokens][576]
  const long long *slots;                      // [T] each token's cache row (< 0: none)
  long long uk_head, kv_block;
  int T, ld, q_heads, page;
  int h0, nh;                                  // the heads h0 .. h0 + nh - 1 (written at the query's heads 0 .. nh - 1)
  float eps;
};

constexpr int QPER = 6, QPD = 2;               // k-blocks per warp (48 / 8); fetched ahead
constexpr int NC = 176;                        // most latent columns of a block (176 | 168 | 168)
constexpr int QPIT = 128 + 8, UPIT = NC + 8;   // shared-memory row pitches (elements)

template <int MT>
struct Sq {
  __align__(16) uint16_t xs[MT][KQ];           // the normalized q_a, FP16
  __align__(16) uint16_t gs[KQ];               // its norm's weight
  __align__(16) float red[NW][SPW * 4][32];
  __align__(16) float part[SPW * 4 * 32];
  __align__(16) float nrm[NW][MT];
  __align__(16) float kvn[2];
  __align__(16) uint4 kvr[72], kvg[64];        // a token's kv_a and k_pe, the kv norm's weight
  __align__(16) uint16_t yb[MT][ROWS];         // this block's q_b outputs, BF16
  __align__(16) uint16_t qn[16][QPIT];         // the head's 128 no-position columns, BF16 (rows T .. 15 zero)
  __align__(16) uint16_t uk[128][UPIT];        // W_UK, this block's columns
  __align__(16) uint8_t sg[MT][NC];            // the absorbed columns, E4M3
  __align__(8) uint64_t bar_uk, bar_qn;
};

template <int MT>
__global__ void __launch_bounds__(NT, 3) k_dsa_query(const QryArgs a) {
  extern __shared__ __align__(128) uint8_t sm_[];
  Sq<MT> &sm = *reinterpret_cast<Sq<MT> *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int part = blockIdx.x, head = blockIdx.y, wh = a.h0 + head, T = a.T;
  const int c0 = part == 0 ? 0 : 176 + 168 * (part - 1), nc = part == 0 ? 176 : 168;
  const uint32_t buk = smem(&sm.bar_uk), bqn = smem(&sm.bar_qn);
  // ----------------------------------------------------------------- before the wait: what qkv_a does not write
  if (tid == 0) {
    mbar_init(buk, 1);
    mbar_init(bqn, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    mbar_expect_arrive(buk, 128 * nc * 2);
    mbar_expect_arrive(bqn, 2 * T * ROWS * 2);
  }
  const uint4 *wp = a.w + ((long long)(wh * 3 + part) * (KQ / 32) + wid * QPER) * 32 * SPW;
  Ring<QPD> ring;
  gemv_fetch<QPD>(wp, ring);
  for (int i = tid; i < 16 * QPIT / 8; i += NT) ((uint4 *)sm.qn)[i] = make_uint4(0u, 0u, 0u, 0u);
  if (tid < KQ / 8) ((uint4 *)sm.gs)[tid] = ((const uint4 *)a.gq)[tid];
  __syncthreads();
  cluster_arrive();                            // this block's barriers are armed, its qn is clear
  if (tid < 128) bulk(smem(sm.uk[tid]), a.uk + wh * a.uk_head + tid * 512 + c0, nc * 2, buk);
  pdl_wait();
  // ------------------------------------------------------------------------------------------- qkv_a has ended
  // the MLA cache's row of token `head` (block 0 of the first T heads): its loads beside the norm's
  const bool ins = part == 0 && head < T;
  if (ins && tid < 72) {
    const uint4 v = *(const uint4 *)(a.p + (long long)head * a.ld + KQ + tid * 8);
    sm.kvr[tid] = v;
    if (tid < 64) {
      sm.kvg[tid] = *(const uint4 *)(a.gkv + tid * 8);
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float u = bf(w[i] & 0xFFFFu), q = bf(w[i] >> 16);
        s = fmaf(u, u, s);
        s = fmaf(q, q, s);
      }
      s = warp_sum(s);
      if (lane == 0) sm.kvn[wid] = s;
    }
  }
  norm_rows<KQ, MT>(a.p, a.ld, T, sm.gs, a.eps, 0, &sm.xs[0][0], sm.nrm);          // (synchronizes: kvn is complete after)
  if (ins && tid < 72) {
    const long long slot = a.slots[head];
    const uint4 v = sm.kvr[tid], k4 = sm.kvg[tid < 64 ? tid : 0];
    const float s = tid < 64 ? rms(sm.kvn[0] + sm.kvn[1], 512.f, a.eps) : 1.f;
    const uint32_t w[4] = {v.x, v.y, v.z, v.w}, g[4] = {k4.x, k4.y, k4.z, k4.w};
    uint32_t o[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float u = bf(w[i >> 1] >> (16 * (i & 1)) & 0xFFFFu), k = bf(g[i >> 1] >> (16 * (i & 1)) & 0xFFFFu);
      o[i >> 2] |= (uint32_t)fp8(tid < 64 ? rbf(u * s * k) : u) << (8 * (i & 3));
    }
    if (slot >= 0)
      *(uint2 *)(a.kv + (slot / a.page) * a.kv_block + (slot % a.page) * 576 + tid * 8) = make_uint2(o[0], o[1]);
  }
  // ------------------------------------------------------------------- q_b: this block's 64 rows, for every token
  float c[SPW][4];
#pragma unroll
  for (int s = 0; s < SPW; s++) c[s][0] = c[s][1] = c[s][2] = c[s][3] = 0.f;
  gemv<QPD, QPER, KQ, MT>(wp, ring, &sm.xs[0][0], wid * QPER, c);
  pdl_launch();
  block_sum(c, sm.red, sm.part);
#pragma unroll
  for (int u = 0; u < 2; u++) {
    const int i = tid + u * NT;
    int row, tok;
    part_index(i, row, tok);
    if (tok < MT) sm.yb[tok][row] = tok < T ? to_bf(sm.part[i] * a.scale[(wh * 3 + part) * ROWS + row]) : (uint16_t)0;
  }
  cluster_wait();                              // (the arrival at the start)
  __syncthreads();
  if (part < 2) {                              // the no-position columns, to the cluster's three blocks
    for (int i = tid; i < T * (ROWS / 8) * 3; i += NT) {
      const int j = i / 3, to = i % 3, t = j / (ROWS / 8), k = j % (ROWS / 8);
      push16(peer(smem(&sm.qn[t][part * ROWS + 8 * k]), to), *(const uint4 *)&sm.yb[t][8 * k], peer(bqn, to));
    }
  } else if (tid < T * (ROWS / 8)) {           // the 64 position columns, straight into the query
    const int t = tid / (ROWS / 8), k = tid % (ROWS / 8);
    uint32_t o[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; i++) o[i >> 2] |= (uint32_t)fp8(bf(sm.yb[t][8 * k + i])) << (8 * (i & 3));
    *(uint2 *)(a.query + ((long long)t * a.q_heads + head) * 576 + 512 + 8 * k) = make_uint2(o[0], o[1]);
  }
  mbar_wait(bqn);
  mbar_wait(buk);
  __syncthreads();
  // ------------------------------------------------------- W_UK: warp w the columns 24 w .. 24 w + 23 of the block's
  {
    float o[3][4];
#pragma unroll
    for (int n = 0; n < 3; n++) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.f;
    uint32_t q[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ks++)
      ldm4(smem(&sm.qn[(lane & 7) + ((lane >> 3 & 1) ? 8 : 0)][16 * ks + 8 * (lane >> 4)]), q[ks]);
#pragma unroll
    for (int n = 0; n < 3; n++) {
      const int col = 24 * wid + 8 * n;
      if (col < nc) {
#pragma unroll
        for (int kp = 0; kp < 4; kp++) {
          uint32_t b[4];
          ldm4t(smem(&sm.uk[32 * kp + lane][col]), b);
#pragma unroll
          for (int h = 0; h < 2; h++) mma_bf16(o[n], q[2 * kp + h], b[2 * h], b[2 * h + 1]);
        }
        const int t = lane >> 2;
        if (t < T) {
          const uint16_t v = (uint16_t)fp8(rbf(o[n][0])) | (uint16_t)fp8(rbf(o[n][1])) << 8;
          *(uint16_t *)&sm.sg[t][col + 2 * (lane & 3)] = v;
        }
      }
    }
  }
  __syncthreads();
  for (int i = tid; i < T * (nc / 8); i += NT) {
    const int t = i / (nc / 8), k = i % (nc / 8);
    *(uint2 *)(a.query + ((long long)t * a.q_heads + head) * 576 + c0 + 8 * k) = *(const uint2 *)&sm.sg[t][8 * k];
  }
}

// ============================================================================================ X: the indexer's query
struct IdxArgs {                               // k31_engine/dsaq.py _Idx has the same fields
  const uint4 *w;                              // wq's packed int8 codes [64 groups of 64 rows][48][4][32]
  const float *scale;                          // [4096]
  const uint16_t *p;                           // qkv_a's rows, BF16 [T][ld]: q_a first
  const uint16_t *gq;                          // the q_a norm's weight, BF16
  const uint16_t *wkv;                         // the index keys and head weights, BF16 [T][kld]: wk 128 | wv 32
  const float *nw, *nb;                        // the key norm's weight and bias [128]
  uint8_t *cache;                              // the index cache: [page: cache_page bytes apart][64 x 128 codes | 64 x 4]
  const long long *slots;                      // [T] each token's cache slot (< 0: none)
  uint8_t *q_out;                              // E4M3 [T][32][128]
  uint16_t *w_out;                             // BF16 [T][32]
  long long cache_page;
  int T, ld, kld;
  float eps, eps_k;
};

constexpr int XK = KQ / 2, XPER = 3, XPD = 2;  // inputs per block; k-blocks per warp (24 / 8); fetched ahead

template <int MT>
struct Sx {
  __align__(16) uint16_t xs[MT][XK];
  __align__(16) uint16_t gs[KQ];
  __align__(16) float red[NW][SPW * 4][32];
  __align__(16) float part[SPW * 4 * 32];      // (read by the block that sums the two halves of K)
  __align__(16) float nrm[NW][MT];
  __align__(16) float y[MT][ROWS];             // the projection's output, BF16-rounded
  __align__(16) float amax[MT];                // (read by the other half of the head's rows)
};

template <int MT>
__global__ void __launch_bounds__(NT, 3) k_dsa_index(const IdxArgs a) {
  extern __shared__ __align__(128) uint8_t sm_[];
  Sx<MT> &sm = *reinterpret_cast<Sx<MT> *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  const int rank = blockIdx.x, head = blockIdx.y, T = a.T, rg = rank >> 1, kh = rank & 1;   // rows 64 rg ..; K half
  const uint4 *wp = a.w + ((long long)(head * 2 + rg) * (KQ / 32) + kh * (XK / 32) + wid * XPER) * 32 * SPW;
  Ring<XPD> ring;
  gemv_fetch<XPD>(wp, ring);
  if (tid < KQ / 8) ((uint4 *)sm.gs)[tid] = ((const uint4 *)a.gq)[tid];
  pdl_wait();
  norm_rows<XK, MT>(a.p, a.ld, T, sm.gs, a.eps, kh * XK, &sm.xs[0][0], sm.nrm);
  float c[SPW][4];
#pragma unroll
  for (int s = 0; s < SPW; s++) c[s][0] = c[s][1] = c[s][2] = c[s][3] = 0.f;
  gemv<XPD, XPER, XK, MT>(wp, ring, &sm.xs[0][0], wid * XPER, c);
  pdl_launch();                                // (not before k_dsa_query's blocks hold their processors: the scorer's
  block_sum(c, sm.red, sm.part);               // would take them, and wait there for this kernel)
  cluster_arrive();
  cluster_wait();
  if (kh == 0) {                               // the two halves of K, the row's scale, BF16; each token's largest value
    const uint32_t other = peer(smem(sm.part), rank + 1);
#pragma unroll
    for (int u = 0; u < 2; u++) {
      const int i = tid + u * NT;
      int row, tok;
      part_index(i, row, tok);
      if (tok < MT) sm.y[tok][row] = rbf((sm.part[i] + peer_f32(other + 4 * i)) * a.scale[(head * 2 + rg) * ROWS + row]);
    }
    __syncthreads();
    // (warp t: token t; two values per lane)
    if (wid < MT) {
      float m = fmaxf(fabsf(sm.y[wid][lane]), fabsf(sm.y[wid][32 + lane]));
#pragma unroll
      for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
      if (lane == 0) sm.amax[wid] = m;
    }
  }
  __syncthreads();
  cluster_arrive();
  cluster_wait();
  if (kh == 0 && wid < T) {
    const float m = fmaxf(fmaxf(sm.amax[wid], peer_f32(peer(smem(&sm.amax[wid]), rank ^ 2))), 1e-10f);
    const float scale = pow2_ceil(m / 448.f), inv = 1.f / scale;
    if (lane < 16) {                           // 4 codes per lane
      uint32_t o = 0u;
#pragma unroll
      for (int i = 0; i < 4; i++) o |= (uint32_t)fp8(sm.y[wid][4 * lane + i] * inv) << (8 * i);
      *(uint32_t *)(a.q_out + ((long long)wid * 32 + head) * 128 + rg * 64 + 4 * lane) = o;
    }
    if (rg == 0 && lane == 16) {
      const float wv = bf(a.wkv[(long long)wid * a.kld + 128 + head]);
      a.w_out[wid * 32 + head] = to_bf((wv * scale) * 0.015625f);              // (1 / sqrt(32 x 128))
    }
  }
  if (rank == 1 && head < T && tid < 16) {     // token `head`'s index key: LayerNorm, BF16, E4M3 with a power-of-two scale
    const long long slot = a.slots[head];      // (16 lanes, 8 values each)
    const uint4 x4 = *(const uint4 *)(a.wkv + (long long)head * a.kld + tid * 8);
    const uint32_t xw[4] = {x4.x, x4.y, x4.z, x4.w};
    float x[8], sum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      x[i] = bf(xw[i >> 1] >> (16 * (i & 1)) & 0xFFFFu);
      sum += x[i];
    }
#pragma unroll
    for (int o = 8; o; o >>= 1) sum += __shfl_xor_sync(0xffffu, sum, o);
    const float mean = sum / 128.f;
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) sq += (x[i] - mean) * (x[i] - mean);
#pragma unroll
    for (int o = 8; o; o >>= 1) sq += __shfl_xor_sync(0xffffu, sq, o);
    const float rstd = rsqrtf(sq / 128.f + a.eps_k);
    float y[8], m = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      y[i] = rbf((x[i] - mean) * rstd * a.nw[tid * 8 + i] + a.nb[tid * 8 + i]);
      m = fmaxf(m, fabsf(y[i]));
    }
#pragma unroll
    for (int o = 8; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffu, m, o));
    const float scale = pow2_ceil(fmaxf(m, 1e-4f) / 448.f), inv = 1.f / scale;
    uint32_t o[2] = {0u, 0u};
#pragma unroll
    for (int i = 0; i < 8; i++) o[i >> 2] |= (uint32_t)fp8(y[i] * inv) << (8 * (i & 3));
    if (slot >= 0) {
      uint8_t *pg = a.cache + (slot / 64) * a.cache_page;
      *(uint2 *)(pg + (slot % 64) * 128 + tid * 8) = make_uint2(o[0], o[1]);
      if (tid == 0) *(uint32_t *)(pg + 64 * 128 + (slot % 64) * 4) = (__float_as_uint(scale) >> 23 & 0xFFu) * 0x01010101u;
    }
  }
  __syncthreads();
  cluster_arrive();                            // no block ends while another reads its shared memory
  cluster_wait();
}

template <typename A>
int launch(cudaStream_t st, void (*k)(A), const A &a, int cs, int heads, size_t smem_bytes, int pdl, int prio) {
  cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
  if (e != cudaSuccess) return (int)e;
  cudaLaunchConfig_t cfg = {};
  cudaLaunchAttribute at[3];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = cs;
  at[0].val.clusterDim.y = 1;
  at[0].val.clusterDim.z = 1;
  int na = 1;
  if (pdl) {
    at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[na++].val.programmaticStreamSerializationAllowed = 1;
  }
  if (prio) {                                  // (lower: its blocks get processors first)
    at[na].id = cudaLaunchAttributePriority;
    at[na++].val.priority = prio;
  }
  cfg.gridDim = dim3(cs, heads, 1);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = smem_bytes;
  cfg.stream = st;
  cfg.attrs = at;
  cfg.numAttrs = na;
  return (int)cudaLaunchKernelEx(&cfg, k, a);
}

}  // namespace dsaq

using namespace dsaq;

extern "C" {

int dsaq_qry_size(void) { return (int)sizeof(QryArgs); }

int dsaq_idx_size(void) { return (int)sizeof(IdxArgs); }

// the launch priorities of the two kernels (0: none; -1: before other kernels' blocks), and at least this much shared
// memory per block of the query's (0: what it uses): the unit's
static int g_prio_q = 0, g_prio_x = 0, g_smem_q = 0;
int dsaq_carveout(int pct) {                   // K31_CARVEOUT: the share (%) of an SM's 256 KB asked for as shared memory
  int rc = 0;
  auto set = [&](auto kernel) {
    const int e = (int)cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, pct);
    if (rc == 0) rc = e;
  };
  set(k_dsa_query<6>);
  set(k_dsa_query<8>);
  set(k_dsa_index<6>);
  set(k_dsa_index<8>);
  return rc;
}
void dsaq_set(int prio_q, int prio_x, int smem_q) {
  g_prio_q = prio_q;
  g_prio_x = prio_x;
  g_smem_q = smem_q;
}

int dsaq_query(void *stream, const void *args, int pdl) {
  const QryArgs *a = (const QryArgs *)args;
  if (a->T < 1 || a->T > MAXT || a->nh < a->T || a->h0 < 0 || a->h0 + a->nh > 96) return 1;   // cudaErrorInvalidValue
  const size_t need = a->T <= 6 ? sizeof(Sq<6>) : sizeof(Sq<8>), smem_bytes = (size_t)g_smem_q > need ? (size_t)g_smem_q : need;
  return launch((cudaStream_t)stream, a->T <= 6 ? k_dsa_query<6> : k_dsa_query<8>, *a, 3, a->nh, smem_bytes, pdl, g_prio_q);
}

int dsaq_index(void *stream, const void *args, int pdl) {
  const IdxArgs *a = (const IdxArgs *)args;
  if (a->T < 1 || a->T > MAXT) return 1;
  return launch((cudaStream_t)stream, a->T <= 6 ? k_dsa_index<6> : k_dsa_index<8>, *a, 4, 32,
                a->T <= 6 ? sizeof(Sx<6>) : sizeof(Sx<8>), pdl, g_prio_x);
}

}  // extern "C"
