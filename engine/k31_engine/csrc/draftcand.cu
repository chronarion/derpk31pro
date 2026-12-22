// K31_DRAFT_CAND (docs/draft-candidates.md): the DSpark drafter's last stage on candidates instead of the whole vocabulary.
//
//   k_select  per request and slice of 512 consecutive tokens: for each of the four draft positions 16 of the largest base
//             logits (BF16) and their places: the top 16 but for the last of them, which are told apart to 1/16 of an
//             octave (ties to the lower token). The verifier's copy of the rows is filled with -inf.
//   k_draft   one conversation's four drafts in one kernel. Blocks 1.. (128) bring their 40 candidates' rows of w2 for
//             all four positions into shared memory, then per position add to each candidate's logit the Markov bias
//             w2[candidate] . w1[token before], rounded to BF16 after each as vLLM's GEMV and add do, and vLLM's Gumbel
//             noise (murmur3 of the request's seed, the position and the token). Block 0 waits for them, applies the
//             request's top-k / top-p (drafttopp.py's bins, over the candidates), takes the largest, writes the drafted
//             token, and lets them start the next position. All 129 have to be on the GPU together (167 KB of shared
//             memory each, one to an SM); nothing else on it waits for them, so they get there.
//   k_step    the same for one position of several conversations (blocks 0 .. R - 1 pick, 160 a request compute).
// K31_DRAFT_FEW: fewer positions than four (n), their rows n a request; k_step only.
// The verifier's rows hold the kept candidates' logits.
//
// Every sum runs in a fixed order, so the same inputs give the same bits in every run and on both stations.
#include <stdint.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>

#define DEV __device__ __forceinline__

namespace draftcand {

constexpr int NP = 4;                                  // draft positions
constexpr int SL = 512, KC = 16, S = 320, HS = S / 2;  // a slice's tokens, its candidates; the slices, a half of them
constexpr int V = SL * S, N = S * KC;                  // the vocabulary, a row's candidates
constexpr int RANK = 512;                              // the Markov head's
constexpr int DC = 32, D = N / DC;                     // k_step: candidates per block, blocks per request
constexpr int D1 = 128, C1 = N / D1;                   // k_draft: blocks, candidates per block and position
constexpr int NT = 256, NJ = N / NT;                   // threads per block, candidates per thread of a pick block
constexpr int H = 256;                                 // top-p bins of 1/17 nat (drafttopp.py)
constexpr float INV_W = 17.f, W = 1.f / 17.f, CLAMP = 536870912.f;
constexpr uint16_t NEG_INF = 0xFF80;

struct Sel {                                           // draftcand.py _Sel
  const uint16_t *base;                                // [rows][ns * SL] BF16, base_stride apart
  uint16_t *ci[2], *cv[2];                             // per half of the vocabulary [rows][HS][KC]: place in the slice, logit
  const long long *idx;                                // [rows]: the request's slot, -1 none
  uint16_t *cache;                                     // the verifier's rows: [slot][position][V], cs0 and cs1 apart
  long long base_stride, cs0, cs1;
  int R, s0, ns, n;                                    // requests; base's first slice, its slices (S or HS); rows a request
                                                       // (its positions, at most NP)
};

struct Step {                                          // draftcand.py _Step
  const uint16_t *w1, *w2, *ci[2], *cv[2];
  const int *ids;                                      // position 0's token before: ids[anchor[r]]
  const long long *anchor;
  long long *tok;                                      // [request][position], tok_stride apart
  const long long *idx, *pos;                          // [requests x n]: slot, the sampled token's position
  const float *temp;                                   // [slots]
  const long long *seeds;
  const float *topp;                                   // [slots] or null
  const int *topk;
  uint16_t *cache;
  float *x, *g;                                        // [R][N] scratch: logits, with noise
  float *bg;                                           // [D1] scratch: a block's largest, and its token
  int *bt;
  unsigned *done;                                      // [R]: blocks done (0 between launches)
  unsigned long long *turn;                            // k_draft: positions drafted << 32 | the last token (0 between)
  unsigned *err;                                       // waits given up
  long long tok_stride, cs0, cs1;
  int i, R, n;                                         // the position; requests; positions a request
};

DEV float bf(uint32_t b) { return __uint_as_float(b << 16); }
DEV uint16_t to_bf(float x) { return __bfloat16_as_ushort(__float2bfloat16(x)); }
// candidate j of row t: the half of the vocabulary it is in, its place there
DEV int half_of(int j) { return j / KC / HS; }
DEV int place_of(int t, int j) { return (t * HS + j / KC % HS) * KC + j % KC; }

// the running sums of the warp's values, lane 0 first
template <typename T>
DEV T warp_scan(T v, int l) {
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const T t = __shfl_up_sync(~0u, v, o);
    if (l >= o) v += t;
  }
  return v;
}

__global__ void __launch_bounds__(SL) k_select(Sel a) {
  __shared__ unsigned long long sm[SL / 32], sg[SL / 32], se[SL / 32];
  __shared__ int hist[NP][64];
  const int r = blockIdx.x % a.R, sl = blockIdx.x / a.R, g = a.s0 + sl, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (tid < NP * 64) hist[tid / 64][tid % 64] = 0;
  uint16_t v[NP];
  int key[NP], d[NP];
#pragma unroll
  for (int i = 0; i < NP; i++) {
    v[i] = NEG_INF;
    if (i >= a.n) continue;
    v[i] = a.base[(r * a.n + i) * a.base_stride + sl * SL + tid];
    const long long slot = a.idx[r * a.n + i];
    if (slot >= 0) {
      uint16_t *c = a.cache + slot * a.cs0 + i * a.cs1 + tid;
      c[g * SL] = NEG_INF;
      if (a.ns < S) c[(g + HS) % S * SL] = NEG_INF;                  // (base is one half: the other half's too)
    }
  }
  unsigned long long m = 0;
#pragma unroll
  for (int i = 0; i < NP; i++) {
    key[i] = v[i] & 0x8000 ? 0x7FFF - (v[i] & 0x7FFF) : 0x8000 + v[i];   // in the logits' order
    int k = key[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) k = max(k, __shfl_xor_sync(~0u, k, o));
    m |= (unsigned long long)k << 16 * i;
  }
  if (l == 0) sm[w] = m;
  __syncthreads();
#pragma unroll
  for (int i = 0; i < NP; i++) {
    int top = 0;
#pragma unroll
    for (int k = 0; k < SL / 32; k++) top = max(top, (int)(sm[k] >> 16 * i & 0xFFFF));
    d[i] = min((top - key[i]) >> 3, 63);                             // bins of 8 values below the slice's largest
    if (d[i] < 63) atomicAdd(&hist[i][d[i]], 1);
  }
  __syncthreads();
  int thr[NP], cnt[NP];                                              // the most bins that hold at most KC, how many
  uint32_t mg[NP], me[NP];
  unsigned long long pg = 0, pe = 0;
#pragma unroll
  for (int i = 0; i < NP; i++) {
    const int lo = warp_scan(hist[i][l], l), hi = __shfl_sync(~0u, lo, 31) + warp_scan(hist[i][32 + l], l);
    const int t = min(__popc(__ballot_sync(~0u, lo <= KC)) + __popc(__ballot_sync(~0u, hi <= KC)), 63);
    const int at = (t + 31) & 31;
    cnt[i] = t == 0 ? 0 : t <= 32 ? __shfl_sync(~0u, lo, at) : __shfl_sync(~0u, hi, at);
    thr[i] = t;
    mg[i] = __ballot_sync(~0u, d[i] < t);
    me[i] = __ballot_sync(~0u, d[i] == t);
    pg |= (unsigned long long)__popc(mg[i]) << 16 * i;
    pe |= (unsigned long long)__popc(me[i]) << 16 * i;
  }
  if (l == 0) sg[w] = pg, se[w] = pe;
  __syncthreads();
  pg = pe = 0;
#pragma unroll
  for (int k = 0; k < SL / 32; k++)
    if (k < w) pg += sg[k], pe += se[k];
  const uint32_t below = (1u << l) - 1;
#pragma unroll
  for (int i = 0; i < NP; i++) {
    int p = KC;
    if (d[i] < thr[i]) p = (int)(pg >> 16 * i & 0xFFFF) + __popc(mg[i] & below);
    else if (d[i] == thr[i]) p = cnt[i] + (int)(pe >> 16 * i & 0xFFFF) + __popc(me[i] & below);
    if (p < KC && i < a.n) {
      const int o = ((r * a.n + i) * HS + g % HS) * KC + p;
      (g < HS ? a.ci[0] : a.ci[1])[o] = (uint16_t)tid;
      (g < HS ? a.cv[0] : a.cv[1])[o] = v[i];
    }
  }
}

// ------------------------------------------------------------------------------------- vLLM's Gumbel noise (gumbel.py)
DEV uint32_t rotl(uint32_t v, int s) { return v << s | v >> (32 - s); }
DEV uint32_t mix(uint32_t h, uint32_t k) {
  k *= 0xCC9E2D51u;
  k = rotl(k, 15);
  k *= 0x1B873593u;
  h ^= k;
  h = rotl(h, 13);
  return h * 5 + 0xE6546B64u;
}
DEV float gumbel(long long seed, long long pos, uint32_t token) {
  uint32_t h = 0;
  h = mix(h, (uint32_t)seed);
  h = mix(h, (uint32_t)(seed >> 32));
  h = mix(h, (uint32_t)pos);
  h = mix(h, token);
  h ^= 16;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  const float u = (float)(int)(h >> 16) * 1.52587890625e-05f + ((float)(int)(h & 0xFFFF) + 0.5f) * 2.3283064365386963e-10f;
  float l;
  if (u < 0.25f) {
    float p = 1.f / 8.f;
    p = 1.f / 7.f + u * p;
    p = 1.f / 6.f + u * p;
    p = 1.f / 5.f + u * p;
    p = 1.f / 4.f + u * p;
    p = 1.f / 3.f + u * p;
    p = 1.f / 2.f + u * p;
    p = 1.f + u * p;
    l = -u * p;
  } else {
    l = logf(fmaxf(1.f - u, 5.960464477539063e-08f));
  }
  return -logf(-l);
}

DEV float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  return v;
}
DEV float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}

// a candidate's logit with the bias, and with the noise (T = 0: without)
DEV void value_of(const Step &a, int t, int i, int token, float base, float bias, float T, long long seed, float &v, float &g) {
  v = bf(to_bf(base + bf(to_bf(bias))));
  g = v;
  if (T != 0.f) g = v / T + gumbel(seed ^ ((long long)i << 32), a.pos[t] - 1 + (1ll << 30), (uint32_t)token);
}
// whether the request truncates its drafts
DEV bool truncates(const Step &a, long long slot, float T) {
  return slot >= 0 && T > 0.f && ((a.topp && a.topp[slot] < 1.f) || (a.topk && a.topk[slot] < V));
}
DEV bool better(float g, int t, float best, int at) { return t >= 0 && (at < 0 || g > best || (g == best && t < at)); }

DEV unsigned now_us() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return (unsigned)(t / 1000);
}
// one thread: until *p >= want (200 ms at most); what it was
DEV unsigned await32(unsigned *p, unsigned want, unsigned *err) {
  const unsigned t0 = now_us();
  unsigned v;
  while ((v = atomicAdd(p, 0u)) < want)
    if (now_us() - t0 > 200000u) {
      atomicAdd(err, 1u);
      break;
    }
  __threadfence();
  return v;
}
DEV unsigned long long await_turn(unsigned long long *p, unsigned want, unsigned *err) {
  const unsigned t0 = now_us();
  unsigned long long v;
  while ((unsigned)((v = *(volatile unsigned long long *)p) >> 32) < want)
    if (now_us() - t0 > 200000u) {
      atomicAdd(err, 1u);
      break;
    }
  __threadfence();
  return v;
}

// --------------------------------------------------------------------------------- one position, several conversations
// 32 candidates of one request: their logits and noised values
DEV void dots(const Step &a) {
  const int q = blockIdx.x - a.R, r = q / D, part = q % D, tid = threadIdx.x, seg = tid & 7, t = r * a.n + a.i;
  const int j = part * DC + (tid >> 3), h = half_of(j), o = place_of(t, j);
  const long long slot = a.idx[t];
  const long long prev = a.i == 0 ? (long long)a.ids[a.anchor[r]] : a.tok[r * a.tok_stride + a.i - 1];
  const int c = (j / KC) * SL + a.ci[h][o];
  const uint4 *pw = (const uint4 *)(a.w2 + (long long)c * RANK) + seg * 8, *pe = (const uint4 *)(a.w1 + prev * RANK) + seg * 8;
  uint4 x[8], y[8];
#pragma unroll
  for (int k = 0; k < 8; k++) x[k] = pw[k], y[k] = pe[k];
  float acc = 0.f;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    const uint32_t wx[4] = {x[k].x, x[k].y, x[k].z, x[k].w}, wy[4] = {y[k].x, y[k].y, y[k].z, y[k].w};
#pragma unroll
    for (int m = 0; m < 4; m++) {
      acc = fmaf(bf(wx[m] & 0xFFFF), bf(wy[m] & 0xFFFF), acc);
      acc = fmaf(__uint_as_float(wx[m] & 0xFFFF0000u), __uint_as_float(wy[m] & 0xFFFF0000u), acc);
    }
  }
#pragma unroll
  for (int k = 4; k; k >>= 1) acc += __shfl_xor_sync(~0u, acc, k);
  if (seg == 0) {
    const float T = slot >= 0 ? a.temp[slot] : 0.f;
    value_of(a, t, a.i, c, bf(a.cv[h][o]), acc, T, slot >= 0 ? a.seeds[slot] : 0, a.x[r * N + j], a.g[r * N + j]);
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) atomicAdd(&a.done[r], 1u);
}

// request r's draft at position i from its x and g (thread 0 has it); the kept candidates' logits go to the verifier
DEV int choose(const Step &a, int r, int i) {
  __shared__ float sh[8], sc[8];
  __shared__ int cnt[H], bj[8], sn[8];
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31, t = r * a.n + i;
  cnt[tid] = 0;
  const long long slot = a.idx[t];
  const float T = slot >= 0 ? a.temp[slot] : 0.f;
  float x[NJ], g[NJ];
  uint16_t ci[NJ];
#pragma unroll
  for (int k = 0; k < NJ; k++) {
    const int j = tid + NT * k;
    x[k] = ((const volatile float *)a.x)[r * N + j];
    g[k] = ((const volatile float *)a.g)[r * N + j];
    ci[k] = ((const volatile uint16_t *)a.ci[half_of(j)])[place_of(t, j)];
  }
  float xm = x[0];
#pragma unroll
  for (int k = 1; k < NJ; k++) xm = fmaxf(xm, x[k]);
  xm = warp_max(xm);
  if (l == 0) sh[w] = xm;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < 8; k++) xm = fmaxf(xm, sh[k]);
  __syncthreads();
  // ---- the request's top-k / top-p over the candidates
  const float p = slot >= 0 && a.topp ? a.topp[slot] : 1.f;
  const int kk = slot >= 0 && a.topk ? a.topk[slot] : V;
  int gs = H, A = 0;
  const float rt = T > 0.f ? 1.f / T : 0.f;
  if (truncates(a, slot, T) && xm > -INFINITY) {
    const float ym = xm * rt;
    A = (int)floorf(fminf(fmaxf(ym * INV_W, -CLAMP), CLAMP));
    float z = 0.f;
    for (int k = 0; k < NJ; k++) {
      const float y = x[k] * rt;
      const int h = A - (int)floorf(fminf(fmaxf(y * INV_W, -CLAMP), CLAMP));
      if (h < H) atomicAdd(&cnt[h], 1);
      if (x[k] > -INFINITY) z += expf(y - ym);
    }
    z = warp_sum(z);
    if (l == 0) sh[w] = z;
    __syncthreads();
    z = 0.f;
    for (int k = 0; k < 8; k++) z += sh[k];
    const float e = fminf((A - tid + 0.5f) * W - ym, 1.f);
    // the bins' running mass and count, thread b's up to bin b (bin 0: the largest token's exact mass)
    float cm = warp_scan(cnt[tid] * expf(e) + (tid == 0 ? 1.f - expf(e) : 0.f), l);
    int cn = warp_scan(cnt[tid], l);
    if (l == 31) sc[w] = cm, sn[w] = cn;
    __syncthreads();
    float before = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++)
      if (k < w) before += sc[k], cn += sn[k];
    cm += before;
    const int gk = __syncthreads_count(cn < kk);                               // the bin of the k-th largest (H: none)
    if (tid == gk) sh[0] = cm;
    __syncthreads();
    const float zk = gk < H ? sh[0] : z;
    int gp = p < 1.f ? __syncthreads_count(cm < p * zk) : H;
    if (p < 1.f && gp > gk) gp = H;
    gs = min(gk, gp);
    __syncthreads();
  }
  // ---- the largest noised value among the kept, its logit row for the verifier
  float best = -INFINITY;
  int at = -1;
#pragma unroll
  for (int k = 0; k < NJ; k++) {
    bool keep = x[k] > -INFINITY;
    if (keep && gs < H)
      keep = x[k] == xm || (int)floorf(fminf(fmaxf(x[k] * rt * INV_W, -CLAMP), CLAMP)) >= A - gs;
    if (!keep) continue;
    const int j = tid + NT * k, c = (j / KC) * SL + ci[k];
    if (better(g[k], c, best, at)) best = g[k], at = c;
    if (slot >= 0) a.cache[slot * a.cs0 + i * a.cs1 + c] = to_bf(x[k]);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float ob = __shfl_xor_sync(~0u, best, o);
    const int oa = __shfl_xor_sync(~0u, at, o);
    if (better(ob, oa, best, at)) best = ob, at = oa;
  }
  if (l == 0) sh[w] = best, bj[w] = at;
  __syncthreads();
  if (tid == 0) {
#pragma unroll
    for (int k = 1; k < 8; k++)
      if (better(sh[k], bj[k], best, at)) best = sh[k], at = bj[k];
  }
  return max(at, 0);
}

__global__ void __launch_bounds__(NT) k_step(Step a) {
  const int b = blockIdx.x, tid = threadIdx.x;
  if (b >= a.R) {
    dots(a);
    return;
  }
  if (tid == 0) await32(&a.done[b], D, a.err);
  __syncthreads();
  const int t = choose(a, b, a.i);
  if (tid == 0) {
    a.tok[b * a.tok_stride + a.i] = t;
    atomicExch(&a.done[b], 0u);
  }
}

// --------------------------------------------------------------------------------------------- one conversation's four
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

struct Sm1 {                                           // k_draft's shared memory, per computing block
  __align__(128) uint16_t rows[NP][C1][RANK];          // the candidates' rows of w2, every position's
  float e[RANK];                                       // w1's row of the token before
  uint64_t full[NP];
  unsigned long long turn;
  int token[NP][C1];
  uint16_t base[NP][C1];
  float bg[C1];
};

DEV void dots1(const Step &a, Sm1 &s) {
  const int q = blockIdx.x - 1, tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  if (tid == 0) {
#pragma unroll
    for (int p = 0; p < NP; p++) mbar_init(&s.full[p]);
    mbar_init_fence();
#pragma unroll
    for (int p = 0; p < NP; p++) mbar_expect(&s.full[p], C1 * RANK * 2);
  }
  int mine = 0;
  if (tid < NP * C1) {
    const int p = tid / C1, c = tid % C1, j = q * C1 + c, h = half_of(j), o = place_of(p, j);
    mine = (j / KC) * SL + a.ci[h][o];
    s.token[p][c] = mine;
    s.base[p][c] = a.cv[h][o];
  }
  __syncthreads();
  if (tid < NP * C1)
    bulk_load(s.rows[tid / C1][tid % C1], a.w2 + (long long)mine * RANK, RANK * 2, &s.full[tid / C1]);
  for (int p = 0; p < NP; p++) {
    long long prev;
    if (p == 0) {
      prev = a.ids[a.anchor[0]];
    } else {
      if (tid == 0) s.turn = await_turn(a.turn, p, a.err);
      __syncthreads();
      prev = (uint32_t)s.turn;
    }
    const uint32_t ew = ((const uint32_t *)(a.w1 + prev * RANK))[tid];
    s.e[2 * tid] = bf(ew & 0xFFFF);
    s.e[2 * tid + 1] = __uint_as_float(ew & 0xFFFF0000u);
    const long long slot = a.idx[p];
    const float T = slot >= 0 ? a.temp[slot] : 0.f;
    __syncthreads();
    mbar_wait(&s.full[p], 0);
    float e[16], acc[C1 / 8];
#pragma unroll
    for (int k = 0; k < 16; k++) e[k] = s.e[l * 16 + k];
#pragma unroll
    for (int c = 0; c < C1 / 8; c++) {
      const uint32_t *row = (const uint32_t *)&s.rows[p][w * (C1 / 8) + c][l * 16];
      float v = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        const uint32_t x = row[k];
        v = fmaf(bf(x & 0xFFFF), e[2 * k], v);
        v = fmaf(__uint_as_float(x & 0xFFFF0000u), e[2 * k + 1], v);
      }
      acc[c] = v;
    }
#pragma unroll
    for (int c = 0; c < C1 / 8; c++) acc[c] = warp_sum(acc[c]);
    if (l < C1 / 8) {
      float bias = acc[0];
#pragma unroll
      for (int c = 1; c < C1 / 8; c++)
        if (l == c) bias = acc[c];
      const int id = w * (C1 / 8) + l, token = s.token[p][id];
      float v, g;
      value_of(a, p, p, token, bf(s.base[p][id]), bias, T, slot >= 0 ? a.seeds[slot] : 0, v, g);
      s.bg[id] = g;
      if (truncates(a, slot, T)) {                                   // (block 0 cuts first)
        a.x[q * C1 + id] = v;
        a.g[q * C1 + id] = g;
      } else if (slot >= 0) {
        a.cache[slot * a.cs0 + p * a.cs1 + token] = to_bf(v);
      }
    }
    __syncthreads();
    if (w == 0) {                                                    // the block's largest
      float best = s.bg[l];
      int at = s.token[p][l];
      if (l < C1 - 32 && better(s.bg[32 + l], s.token[p][32 + l], best, at)) best = s.bg[32 + l], at = s.token[p][32 + l];
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ob = __shfl_xor_sync(~0u, best, o);
        const int oa = __shfl_xor_sync(~0u, at, o);
        if (better(ob, oa, best, at)) best = ob, at = oa;
      }
      if (l == 0) a.bg[q] = best, a.bt[q] = at;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) atomicAdd(a.done, 1u);
  }
}

DEV void pick1(const Step &a) {
  __shared__ float sh[4];
  __shared__ int bj[4];
  const int tid = threadIdx.x, w = tid >> 5, l = tid & 31;
  for (int p = 0; p < NP; p++) {
    if (tid == 0) await32(a.done, D1 * (p + 1), a.err);
    __syncthreads();
    const long long slot = a.idx[p];
    int token;
    if (truncates(a, slot, slot >= 0 ? a.temp[slot] : 0.f)) {
      token = choose(a, 0, p);
    } else {
      float best = -INFINITY;
      int at = -1;
      if (tid < D1) best = ((const volatile float *)a.bg)[tid], at = ((const volatile int *)a.bt)[tid];
#pragma unroll
      for (int o = 16; o; o >>= 1) {
        const float ob = __shfl_xor_sync(~0u, best, o);
        const int oa = __shfl_xor_sync(~0u, at, o);
        if (better(ob, oa, best, at)) best = ob, at = oa;
      }
      if (l == 0 && w < D1 / 32) sh[w] = best, bj[w] = at;
      __syncthreads();
#pragma unroll
      for (int k = 1; k < D1 / 32; k++)
        if (better(sh[k], bj[k], best, at)) best = sh[k], at = bj[k];
      token = max(at, 0);
    }
    if (tid == 0) {
      a.tok[p] = token;
      __threadfence();
      if (p < NP - 1) {
        atomicExch(a.turn, (unsigned long long)(p + 1) << 32 | (unsigned)token);
      } else {                                                       // (no block waits for either any more)
        atomicExch(a.done, 0u);
        atomicExch(a.turn, 0ull);
      }
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(NT, 1) k_draft(Step a) {
  extern __shared__ __align__(128) uint8_t sm_[];
  if (blockIdx.x == 0) pick1(a);
  else dots1(a, *(Sm1 *)sm_);
}

}  // namespace draftcand

using namespace draftcand;

extern "C" {

int draftcand_sizes(int which) {
  const int v[] = {(int)sizeof(Sel), (int)sizeof(Step), V, N, NP, (int)sizeof(Sm1)};
  return which >= 0 && which < 6 ? v[which] : -1;
}

int draftcand_select(void *stream, const void *args) {
  const Sel a = *(const Sel *)args;
  if (a.R < 1 || a.n < 1 || a.n > NP || (a.ns != S && a.ns != HS) || a.s0 % HS || a.s0 < 0 || a.s0 + a.ns > S) return 1;
  k_select<<<a.R * a.ns, SL, 0, (cudaStream_t)stream>>>(a);
  return (int)cudaGetLastError();
}

// position a.i of a.R requests
int draftcand_step(void *stream, const void *args) {
  const Step a = *(const Step *)args;
  if (a.R < 1 || a.n < 1 || a.n > NP || a.i < 0 || a.i >= a.n) return 1;
  k_step<<<a.R + a.R * D, NT, 0, (cudaStream_t)stream>>>(a);
  return (int)cudaGetLastError();
}

// one request's four positions
int draftcand_draft(void *stream, const void *args) {
  const Step a = *(const Step *)args;
  if (a.R != 1 || a.n != NP) return 1;
  const cudaError_t e = cudaFuncSetAttribute(k_draft, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Sm1));
  if (e != cudaSuccess) return (int)e;
  k_draft<<<1 + D1, NT, sizeof(Sm1), (cudaStream_t)stream>>>(a);
  return (int)cudaGetLastError();
}

}  // extern "C"
