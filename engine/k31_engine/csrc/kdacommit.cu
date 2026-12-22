// K31_COMMIT_CUDA (docs/decode-kernels.md): RecoverSSM's state commit for every KDA layer in one kernel: each head's FP32
// state with the accepted tokens folded in, and the convolution states' compaction. It takes the place of vLLM's two
// Triton kernels (_commit_kda_state_kernel, 26,496 programs, and _compact_conv_state_kernel, 9,936); the plan kernel
// before them is vLLM's.
//
// For a request that keeps n tokens, with d_t the tokens' decays, k_t their unit keys, u_t the verify's corrections:
//   S' = S diag(d_0 .. d_(n-1)) + sum_(t < n) u_t (k_t d_(t+1) .. d_(n-1))^T        (per head: 128 values x 128 keys)
// The decays use vLLM's instructions (exp, sigmoid, rsqrt); the sum runs S d first, then t = 0 .. n - 1, each term one
// fused multiply-add, so the last FP32 bits can differ from the Triton kernel's; every run and both stations give the
// same bits (each head is computed by one block, in one order).
//
// One block per SM goes over the (request, layer, head) tiles a grid's width apart. A head's 64 KB state streams through
// a ring of three shared-memory buffers: one loading (one bulk copy per state, one per record array), one being
// folded in place, one being written back (a bulk copy too); plain loads reach about a third of the memory's speed.
//
// A request that crosses a block boundary (vLLM's align mode, once per 16,384 tokens) has the tokens before the boundary
// folded first and that state written to the boundary's slot, then the rest to its final slot.
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define DEV __device__ __forceinline__

namespace kdacommit {

constexpr int K = 128;                       // a head's keys, and its value rows
constexpr int NW = 8, NT = NW * 32;          // warps and threads per block
constexpr int RW = K / NW;                   // value rows per warp
constexpr int NB = 3;                        // state buffers
constexpr int SB = K * K * 4;                // a head's state, bytes
constexpr int HIST = 3;                      // the convolution's history, tokens
constexpr int MAXR = 16;                     // requests

struct Args {                                // k31_engine/kdacommit.py _Args has the same fields
  const long long *state, *state_slot;       // [layers]: the states' address, elements from slot to slot (FP32)
  const long long *corr, *corr_row;          // ... the corrections u_t: [request][head][q][K] FP32
  const long long *kg, *kg_row;              // ... the keys and raw gates: [request][head][q][2 K] BF16
  const long long *conv, *conv_slot, *conv_ch, *conv_tok;   // ... the convolution states (BF16): elements from slot to
                                             // slot, channel to channel, token to token
  const float *a_log, *dt_bias;              // [layers][heads], [layers][heads][K]
  const int *slots, *lens, *finals, *bounds, *blens;   // the plan, per request: the source slot (slot_stride apart),
                                             // tokens kept, final slot, boundary slot (0: none), tokens before it
  float lower;                               // the gate's lower bound
  int slot_stride, layers, heads, h0, nh, reqs, q;
};

// ------------------------------------------------------------------------------------------------------- scalars
DEV float bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
// Triton's tl.exp, "/", tl.sigmoid and tl.rsqrt on FP32 (the stock kernels' instructions)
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
DEV float t_sigmoid(float x) { return t_div(1.f, 1.f + t_exp(-x)); }
DEV float t_rsqrt(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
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
DEV float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}
// ------------------------------------------------------------------------------------------- bulk copies, barriers
DEV uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint64_t *bar) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(bar))); }
DEV void mbar_init_fence() { asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
DEV void mbar_expect(uint64_t *bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint64_t *bar, uint32_t phase) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}\n" ::"r"(smem_u32(bar)), "r"(phase) : "memory");
}
DEV void bulk_load(void *dst, const void *src, uint32_t bytes, uint64_t *bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
DEV void bulk_store(void *dst, const void *src, uint32_t bytes) {
  asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(smem_u32(src)), "r"(bytes)
               : "memory");
}
DEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
// until at most N committed groups still read shared memory / are not complete
template <int N> DEV void bulk_read_done() { asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(N) : "memory"); }
DEV void bulk_done() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
// this block's plain writes to shared memory before a bulk copy reads them
DEV void async_fence() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

template <int Q>
struct Sm {
  __align__(128) float st[NB][K * K];                // the states: [value][key]
  __align__(16) float u[NB][Q][K];                   // the corrections
  __align__(16) uint16_t kg[NB][Q][2 * K];           // the keys and raw gates
  __align__(16) float kn[Q][K], dc[Q][K];            // unit keys, decays
  uint64_t full[NB];                                 // a buffer's bytes have landed
  int act[MAXR], nact;                               // the requests that keep tokens
};

struct Tile { int b, l, h; };
template <int Q>
DEV Tile tile_of(const Args &a, const Sm<Q> &sm, int i) {
  const int per = a.layers * a.nh, r = i % per;
  return {sm.act[i / per], r / a.nh, a.h0 + r % a.nh};
}
DEV uint8_t *state_at(const Args &a, int l, int h, long long slot) {
  return (uint8_t *)((float *)a.state[l] + slot * a.state_slot[l] + (long long)h * K * K);
}

// one thread: tile i's state and records on their way into buffer b
template <int Q>
DEV void issue(const Args &a, Sm<Q> &sm, int i, int b) {
  const Tile t = tile_of<Q>(a, sm, i);
  const uint32_t rec = (uint32_t)min(a.lens[t.b], Q) * K * 4;
  mbar_expect(&sm.full[b], SB + 2 * rec);
  bulk_load(sm.u[b], (const float *)a.corr[t.l] + (long long)t.b * a.corr_row[t.l] + (long long)t.h * a.q * K, rec,
            &sm.full[b]);
  bulk_load(sm.kg[b], (const uint16_t *)a.kg[t.l] + (long long)t.b * a.kg_row[t.l] + (long long)t.h * a.q * 2 * K, rec,
            &sm.full[b]);
  bulk_load(sm.st[b], state_at(a, t.l, t.h, a.slots[t.b * a.slot_stride]), SB, &sm.full[b]);
}

// every thread: tokens t0 .. t1 - 1 folded into buffer b's state
template <int Q>
DEV void fold(const Args &a, Sm<Q> &sm, int b, int t0, int t1, float A, float4 bias, int lane, int wid) {
  if (wid >= t0 && wid < t1) {                       // warp t: token t's unit key and decays
    const uint16_t *kp = sm.kg[b][wid] + 4 * lane;
    const uint32_t k01 = ((const uint32_t *)kp)[0], k23 = ((const uint32_t *)kp)[1];
    const uint32_t g01 = ((const uint32_t *)(kp + K))[0], g23 = ((const uint32_t *)(kp + K))[1];
    const float k0 = bf((uint16_t)k01), k1 = bf((uint16_t)(k01 >> 16)), k2 = bf((uint16_t)k23),
                k3 = bf((uint16_t)(k23 >> 16));
    const float r = t_rsqrt(warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + 1e-6f);
    *(float4 *)&sm.kn[wid][4 * lane] = make_float4(k0 * r, k1 * r, k2 * r, k3 * r);
    *(float4 *)&sm.dc[wid][4 * lane] =
        make_float4(t_exp(a.lower * t_sigmoid(A * (bf((uint16_t)g01) + bias.x))),
                    t_exp(a.lower * t_sigmoid(A * (bf((uint16_t)(g01 >> 16)) + bias.y))),
                    t_exp(a.lower * t_sigmoid(A * (bf((uint16_t)g23) + bias.z))),
                    t_exp(a.lower * t_sigmoid(A * (bf((uint16_t)(g23 >> 16)) + bias.w))));
  }
  __syncthreads();
  // this lane's four keys: the whole decay, and each token's key times the decays after it
  float4 d = make_float4(1.f, 1.f, 1.f, 1.f), w[Q];
#pragma unroll
  for (int t = Q - 1; t >= 0; t--) {
    w[t] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (t >= t0 && t < t1) {
      const float4 kn = *(const float4 *)&sm.kn[t][4 * lane], dc = *(const float4 *)&sm.dc[t][4 * lane];
      w[t] = make_float4(kn.x * d.x, kn.y * d.y, kn.z * d.z, kn.w * d.w);
      d = make_float4(d.x * dc.x, d.y * dc.y, d.z * dc.z, d.w * dc.w);
    }
  }
  float4 *S = (float4 *)sm.st[b] + wid * RW * 32 + lane;
#pragma unroll 4
  for (int r = 0; r < RW; r++) {
    const float4 s = S[r * 32];
    float2 p = mul2(s.x, s.y, d.x, d.y), q = mul2(s.z, s.w, d.z, d.w);
#pragma unroll
    for (int t = 0; t < Q; t++)
      if (t >= t0 && t < t1) {
        const float uv = sm.u[b][t][wid * RW + r];
        p = fma2(uv, uv, w[t].x, w[t].y, p);
        q = fma2(uv, uv, w[t].z, w[t].w, q);
      }
    S[r * 32] = make_float4(p.x, p.y, q.x, q.y);
  }
}

// Q: the most tokens a request keeps
template <int Q>
__global__ void __launch_bounds__(NT, 1) k_kda_commit(const Args a) {
  extern __shared__ __align__(128) uint8_t sm_[];
  Sm<Q> &sm = *reinterpret_cast<Sm<Q> *>(sm_);
  const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, G = gridDim.x;
  if (tid == 0) {
#pragma unroll
    for (int b = 0; b < NB; b++) mbar_init(&sm.full[b]);
    mbar_init_fence();
    int n = 0;
    for (int b = 0; b < a.reqs; b++)
      if (a.slots[b * a.slot_stride] > 0 && a.lens[b] > 0 && a.finals[b] > 0) sm.act[n++] = b;
    sm.nact = n;
  }
  __syncthreads();
  const int nt = sm.nact * a.layers * a.nh;
  if (tid == 0)
    for (int i = 0; i < NB - 1; i++)
      if ((int)blockIdx.x + i * G < nt) issue<Q>(a, sm, blockIdx.x + i * G, i);
  for (int j = 0;; j++) {
    const int i = blockIdx.x + j * G, b = j % NB;
    if (i >= nt) break;
    const Tile t = tile_of<Q>(a, sm, i);
    const int n = min(a.lens[t.b], Q), fin = a.finals[t.b], bnd = a.bounds[t.b], bl = min(a.blens[t.b], n);
    const long long src = a.slots[t.b * a.slot_stride];
    const float4 bias = *(const float4 *)(a.dt_bias + (long long)(t.l * a.heads + t.h) * K + 4 * lane);
    const float al = a.a_log[t.l * a.heads + t.h];
    // the head's 384 convolution channels (q's, k's, v's): the history after the kept tokens, read now and written at
    // the tile's end
    uint16_t cv[2][HIST], cb[2][HIST];
    const long long cch = a.conv_ch[t.l], ctk = a.conv_tok[t.l];
    uint16_t *cs = (uint16_t *)a.conv[t.l];
    const uint16_t *c0 = cs + src * a.conv_slot[t.l];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int c = tid + e * NT;
      const long long ch = ((long long)(c / K) * a.heads * K + (long long)t.h * K + c % K) * cch;
#pragma unroll
      for (int s = 0; s < HIST; s++) {
        cv[e][s] = cb[e][s] = 0;
        if (c < 3 * K) {
          cv[e][s] = c0[ch + (n - 1 + s) * ctk];
          if (bnd > 0) cb[e][s] = c0[ch + (bl - 1 + s) * ctk];
        }
      }
    }
    mbar_wait(&sm.full[b], (uint32_t)((j / NB) & 1));
    const float A = t_exp(al);
    int from = 0;
    if (bnd > 0) {
      fold<Q>(a, sm, b, 0, bl, A, bias, lane, wid);
      async_fence();
      __syncthreads();
      if (tid == 0) {
        bulk_store(state_at(a, t.l, t.h, bnd), sm.st[b], SB);
        bulk_commit();
        bulk_read_done<0>();
      }
      __syncthreads();
      from = bl;
    }
    if (from < n) fold<Q>(a, sm, b, from, n, A, bias, lane, wid);
    async_fence();
    __syncthreads();
    if (tid == 0) {
      bulk_store(state_at(a, t.l, t.h, fin), sm.st[b], SB);
      bulk_commit();
      const int next = i + (NB - 1) * G;
      if (next < nt) {
        bulk_read_done<1>();                         // (the buffer the next tile loads into has been written back)
        issue<Q>(a, sm, next, (b + NB - 1) % NB);
      }
    }
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const int c = tid + e * NT;
      const long long ch = ((long long)(c / K) * a.heads * K + (long long)t.h * K + c % K) * cch;
      if (c < 3 * K) {
#pragma unroll
        for (int s = 0; s < HIST; s++) {
          if (bnd > 0) cs[bnd * a.conv_slot[t.l] + ch + s * ctk] = cb[e][s];
          cs[fin * a.conv_slot[t.l] + ch + s * ctk] = cv[e][s];
        }
      }
    }
  }
  if (tid == 0) bulk_done();
}

template <int Q>
int launch(cudaStream_t st, const Args *a, int blocks) {
  const int smem = (int)sizeof(Sm<Q>);
  cudaError_t e = cudaFuncSetAttribute(k_kda_commit<Q>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (e != cudaSuccess) return (int)e;
  k_kda_commit<Q><<<blocks, NT, smem, st>>>(*a);
  return (int)cudaGetLastError();
}

}  // namespace kdacommit

using namespace kdacommit;

extern "C" {

int kdacommit_args_size(void) { return (int)sizeof(Args); }
int kdacommit_smem(int q) { return (int)(q <= 5 ? sizeof(Sm<5>) : q <= 6 ? sizeof(Sm<6>) : sizeof(Sm<8>)); }

// at most q tokens per request (q <= 8: the shared memory's room, 229,468 bytes at 8 of the 232,448 a block may take),
// on `blocks` SMs. q = 7 and 8: the copy drafts' 8-row steps (derpk31duo's docs/copy-drafts.md)
int kdacommit_launch(void *stream, const void *args, int blocks, int q) {
  const Args *a = (const Args *)args;
  if (blocks < 1 || q < 1 || q > 8 || a->reqs < 1 || a->reqs > MAXR || a->nh < 1 || a->h0 < 0 ||
      a->h0 + a->nh > a->heads || a->layers < 1)
    return 1;                                        // cudaErrorInvalidValue
  const int tiles = a->reqs * a->layers * a->nh;
  const int n = blocks < tiles ? blocks : tiles;
  return q <= 5 ? launch<5>((cudaStream_t)stream, a, n) : q <= 6 ? launch<6>((cudaStream_t)stream, a, n)
                : launch<8>((cudaStream_t)stream, a, n);
}

}  // extern "C"
