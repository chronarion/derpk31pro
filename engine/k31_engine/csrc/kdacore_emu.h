// CPU tests only: kdacore.cu's and i8rows.cu's kernels compiled for the host (g++ -DKDACORE_EMU): one block = NT fibers (ucontext) on one
// host thread, switched at __syncthreads and at every warp operation (shuffles, ldmatrix, the MMA). The tensor-core
// operations are written out from their fragment layouts (mma.sync m16n8k16, ldmatrix m8n8); the scalar operations are
// the IEEE ones they approximate. Build: tests/test_kda_core_cpu.py does it.
#pragma once
#include <ucontext.h>
#include <vector_functions.h>
#include <vector_types.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#undef __global__
#undef __device__
#undef __forceinline__
#undef __launch_bounds__
#undef __align__
#undef __grid_constant__
#define __grid_constant__
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(n) __attribute__((aligned(n)))

namespace kda_emu {
struct Dim3 { int x, y, z; };
inline Dim3 tid{0, 0, 0}, bid{0, 0, 0}, grid{1, 1, 1};
inline std::vector<ucontext_t> ctx;
inline ucontext_t sched;
inline std::vector<char> done;
inline std::vector<long> bgen;                 // block barriers each fiber has passed
inline int n_threads = 0, barrier_count = 0, barrier_dead = 0;
inline long barrier_gen = 0, barrier_gen2 = 0;
inline int warp_count[64];
inline long warp_gen[64];
inline uint64_t xchg[64][32][8];
inline std::vector<uint8_t> smem;

inline void yield() {
  const int t = tid.x;
  swapcontext(&ctx[t], &sched);
}
// every lane of the warp arrives before any goes on
inline void warp_sync() {
  const int w = tid.x >> 5;
  const long g = warp_gen[w];
  if (++warp_count[w] == 32) {
    warp_count[w] = 0;
    warp_gen[w]++;
    return;
  }
  while (warp_gen[w] == g) yield();
}
inline void block_sync() {
  const long g = barrier_gen;
  if (++barrier_count == n_threads) {
    barrier_count = 0;
    barrier_gen++;
    return;
  }
  while (barrier_gen == g) yield();
}
inline void (*body)(void *) = nullptr;
inline void *body_arg = nullptr;
inline void entry() {
  body(body_arg);
  done[tid.x] = 1;
  swapcontext(&ctx[tid.x], &sched);
}
// one block of n threads running fn(arg); false if it deadlocks (a lane left a warp operation or barrier out)
inline bool run_block(int n, size_t smem_bytes, void (*fn)(void *), void *arg) {
  constexpr size_t STK = 256 * 1024;
  static std::vector<char> stacks;
  stacks.resize((size_t)n * STK);
  smem.assign(smem_bytes + 256, 0xA5);
  ctx.assign(n, ucontext_t{});
  done.assign(n, 0);
  n_threads = n;
  barrier_count = 0;
  barrier_gen = 0;
  for (int w = 0; w < 64; w++) warp_count[w] = 0, warp_gen[w] = 0;
  body = fn;
  body_arg = arg;
  for (int t = 0; t < n; t++) {
    getcontext(&ctx[t]);
    ctx[t].uc_stack.ss_sp = stacks.data() + (size_t)t * STK;
    ctx[t].uc_stack.ss_size = STK;
    ctx[t].uc_link = &sched;
    makecontext(&ctx[t], entry, 0);
  }
  for (long idle = 0; idle < 20000;) {
    bool any = false;
    const long g0 = barrier_gen + barrier_gen2;
    long wg0 = 0;
    for (int w = 0; w < 64; w++) wg0 += warp_gen[w];
    int nd0 = 0, nd1 = 0;
    for (int t = 0; t < n; t++) nd0 += done[t];
    for (int t = 0; t < n; t++) {
      if (done[t]) continue;
      any = true;
      tid.x = t;
      swapcontext(&sched, &ctx[t]);
    }
    if (!any) return true;
    long wg1 = 0;
    for (int w = 0; w < 64; w++) wg1 += warp_gen[w];
    for (int t = 0; t < n; t++) nd1 += done[t];
    idle = (g0 == barrier_gen + barrier_gen2 && wg0 == wg1 && nd0 == nd1) ? idle + 1 : 0;
    if (idle > 4) return false;
  }
  return false;
}
inline uint8_t *smem_base() {
  return (uint8_t *)(((uintptr_t)smem.data() + 127) / 128 * 128);
}
}  // namespace kda_emu

#define threadIdx kda_emu::tid
#define blockIdx kda_emu::bid
#define gridDim kda_emu::grid
#define KDACORE_SMEM() kda_emu::smem_base()

inline void __syncthreads() { kda_emu::block_sync(); }
inline void sync_hi() {                        // a named barrier of the block's threads 128-255
  static int count = 0;
  static long gen = 0;
  const long g = gen;
  if (++count == 128) {
    count = 0;
    gen++;
    kda_emu::barrier_gen2++;
    return;
  }
  while (gen == g) kda_emu::yield();
}
inline float __shfl_xor_sync(unsigned, float v, int off) {
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  uint32_t u;
  std::memcpy(&u, &v, 4);
  kda_emu::xchg[w][l][0] = u;
  kda_emu::warp_sync();
  u = (uint32_t)kda_emu::xchg[w][l ^ off][0];
  kda_emu::warp_sync();
  float r;
  std::memcpy(&r, &u, 4);
  return r;
}
inline float __uint_as_float(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
inline uint32_t __float_as_uint(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
template <typename T> inline T min(T a, T b) { return a < b ? a : b; }
template <typename T> inline T max(T a, T b) { return a > b ? a : b; }

typedef uintptr_t saddr_t;
inline float bf(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
inline uint16_t to_bf(float f) {               // round to nearest, ties to even
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t lo = u & 0xFFFFu;
  uint32_t hi = u >> 16;
  if (lo > 0x8000u || (lo == 0x8000u && (hi & 1))) hi++;
  return (uint16_t)hi;
}
inline float t_exp(float x) { return std::exp(x); }
inline float t_div(float a, float b) { return a / b; }
inline float t_rcp(float x) { return 1.f / x; }
inline float t_sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
inline float t_rsqrt(float x) { return 1.f / std::sqrt(x); }
inline float t_sqrt(float x) { return std::sqrt(x); }
inline float2 mul2(float a0, float a1, float b0, float b1) { return make_float2(a0 * b0, a1 * b1); }
inline float2 fma2(float a0, float a1, float b0, float b1, float2 c) {
  return make_float2(std::fma(a0, b0, c.x), std::fma(a1, b1, c.y));
}
inline saddr_t smem_u32(const void *p) { return (saddr_t)p; }
inline uint32_t e4m3x2(uint32_t x) {
  uint32_t r = 0;
  for (int i = 0; i < 2; i++) {
    const uint32_t b = (x >> (16 * i)) & 0xFF;
    const int e = (b >> 3) & 15, m = b & 7;
    float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(m / 8.f, -6);
    if (b & 0x80) v = -v;
    r |= (uint32_t)to_bf(v) << (16 * i);
  }
  return r;
}
inline void ldm(saddr_t addr, uint32_t *d, int nm) {
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  kda_emu::xchg[w][l][0] = addr;
  kda_emu::warp_sync();
  for (int m = 0; m < nm; m++) {
    const uint16_t *row = (const uint16_t *)(uintptr_t)kda_emu::xchg[w][m * 8 + l / 4][0];
    d[m] = (uint32_t)row[(l % 4) * 2] | (uint32_t)row[(l % 4) * 2 + 1] << 16;
  }
  kda_emu::warp_sync();
}
inline void ldm4(saddr_t addr, uint32_t *d) { ldm(addr, d, 4); }
inline void ldm2(saddr_t addr, uint32_t *d) { ldm(addr, d, 2); }
inline void mma_bf16(float *c, const uint32_t *a, const uint32_t *b) {
  const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  for (int i = 0; i < 4; i++) kda_emu::xchg[w][l][i] = a[i];
  for (int i = 0; i < 2; i++) kda_emu::xchg[w][l][4 + i] = b[i];
  kda_emu::warp_sync();
  auto half = [](uint64_t v, int h) { return bf((uint16_t)(v >> (16 * h))); };
  auto A = [&](int m, int k) {
    return half(kda_emu::xchg[w][(m & 7) * 4 + (k & 7) / 2][(m >> 3) + ((k >> 3) ? 2 : 0)], k & 1);
  };
  auto B = [&](int k, int n) { return half(kda_emu::xchg[w][n * 4 + (k & 7) / 2][4 + (k >> 3)], k & 1); };
  float r[4];
  for (int e = 0; e < 4; e++) {
    const int m = l / 4 + (e >= 2 ? 8 : 0), n = (l % 4) * 2 + (e & 1);
    float s = 0.f;
    for (int k = 0; k < 16; k++) s += A(m, k) * B(k, n);
    r[e] = c[e] + s;
  }
  kda_emu::warp_sync();
  for (int e = 0; e < 4; e++) c[e] = r[e];
}
inline uint32_t used(uint32_t v) { return v; }
inline void pdl_wait() {}
inline void pdl_launch() {}

// i8rows.cu: f16 pairs are kept as BF16 pairs (its values, BF16 rows and 8-bit codes, are exact in both); a tensor copy
// is done on the spot, so its barriers have nothing to wait for
struct alignas(64) TMap { const char *p; size_t pitch; int bw, bh; char pad[96]; };   // rows `pitch` bytes apart; boxes
namespace kda_emu {
inline TMap tmap(const void *p, size_t pitch, int bw, int bh) { return TMap{(const char *)p, pitch, bw, bh, {}}; }
}  // namespace kda_emu
inline uint16_t to_f16(float a) { return to_bf(a); }
inline uint32_t f16x2(float a, float b) { return (uint32_t)to_bf(a) | (uint32_t)to_bf(b) << 16; }
inline void mma_f16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
  const uint32_t b[2] = {b0, b1};
  mma_bf16(c, a, b);
}
constexpr float OFS = 0.f;                     // (a code + 1024 is not a BF16 value: the weights as they are)
inline void dec_i8(uint32_t w, uint32_t *a) {
  auto v = [&](int i) { return (float)(int)((w >> (8 * i)) & 0xFF) - 128.f; };
  a[0] = f16x2(v(0), v(2));
  a[1] = f16x2(v(1), v(3));
}
inline void bulk_g2s(void *dst, const void *src, uint32_t bytes, uint64_t *) { std::memcpy(dst, src, bytes); }
// a barrier word: bits 0-23 the phases done, 24-39 the arrivals of this one, 48-63 the arrivals it takes
inline void mbar_init(uint64_t *bar, uint32_t n) { *bar = (uint64_t)n << 48; }
inline void mbar_init_fence() {}
inline void mbar_arrive(uint64_t *bar) {
  uint64_t v = *bar + (1ull << 24);
  if (((v >> 24) & 0xFFFF) == (v >> 48)) {
    v = (v & ~(0xFFFFull << 24)) + 1;
    kda_emu::barrier_gen2++;
  }
  *bar = v;
}
inline void mbar_expect(uint64_t *bar, uint32_t) { mbar_arrive(bar); }      // (the copies before it are done)
inline void mbar_wait(uint64_t *bar, uint32_t parity) {
  while ((*(volatile uint64_t *)bar & 1) == parity) kda_emu::yield();
}
inline uint32_t ldcg1(const void *p) { return *(const uint32_t *)p; }
inline int flag(const int *p) { return *p; }
inline void spin() { kda_emu::yield(); }
inline bool mbar_test(uint64_t *bar, uint32_t parity) { return (*(volatile uint64_t *)bar & 1) != parity; }
inline void set_flag(int *p) { *p = 1; kda_emu::barrier_gen2++; }
inline void wait_flag(const int *p) { while (*(const volatile int *)p == 0) kda_emu::yield(); }
inline void __syncwarp() { kda_emu::warp_sync(); }
inline void tma2d(const TMap *tm, const void *dst, uint32_t c0, uint32_t c1, uint64_t *) {   // c0 in 4-byte elements
  for (int i = 0; i < tm->bh; i++) std::memcpy((char *)dst + (size_t)i * tm->bw, tm->p + (size_t)(c1 + i) * tm->pitch + c0 * 4, tm->bw);
}
inline uint2 ldcg2(const void *p) { uint2 v; std::memcpy(&v, p, 8); return v; }
inline uint64_t gtime() { return 0; }
inline uint64_t ld_sys(const void *p) { return *(const uint64_t *)p; }
inline uint32_t ld_rlx(const void *p) { return *(const uint32_t *)p; }
inline uint4 ldcg4(const void *p) { uint4 v; std::memcpy(&v, p, 16); return v; }
template <typename T, typename U> inline T atomicAdd(T *p, U v) { T o = *p; *p += v; return o; }
template <typename T, typename U> inline T atomicExch(T *p, U v) { T o = *p; *p = v; return o; }
template <typename T, typename U> inline T atomicMax(T *p, U v) { T o = *p; if (v > o) *p = v; return o; }
inline void __threadfence_system() {}
inline void __threadfence() {}
inline void st_sys(void *p, unsigned long long v) { *(unsigned long long *)p = v; }
inline void ring_word(void *slot, unsigned long long r, unsigned long long len, unsigned long long off, bool) {
  *(unsigned long long *)slot = ((r & 0xffull) << 56) | (((len >> 4) & 0xffffffull) << 32) | (off & 0xffffffffull);
}
