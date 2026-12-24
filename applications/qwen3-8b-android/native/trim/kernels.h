#pragma once
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>
#include <string.h>
#include <errno.h>
#include <pthread.h>
#ifdef __x86_64__
#include <immintrin.h>
#else
#include <arm_neon.h>
#endif

using U = uint32_t;
using H = uint16_t;
using Byte = uint8_t;
using I = int64_t;
constexpr int NT = 4;
#define check(x)                                                                                   \
    do {                                                                                           \
        if (!(x)) {                                                                                \
            fprintf(stderr, "failed line %s %d: %s (%s)\n", __FILE__, __LINE__, #x,                \
                    strerror(errno));                                                              \
            abort();                                                                               \
        }                                                                                          \
    } while (0)
static int small(int x, int y) { return x < y ? x : y; }
template <class T> static T *mem(size_t n) {
    void *p = nullptr;
    check(posix_memalign(&p, 4096, n * sizeof(T)) == 0);
    return (T *)p;
}
static inline float f(H x) {
    float v;
    U y = U(x) << 16;
    memcpy(&v, &y, 4);
    return v;
}
static inline H b(float v) {
    U y;
    memcpy(&y, &v, 4);
    return H((y + 0x7fff + ((y >> 16) & 1)) >> 16);
}
static double clock_s(clockid_t mode = CLOCK_MONOTONIC) {
    timespec t;
    clock_gettime(mode, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}
static pthread_barrier_t syncThreads;
static void (*task)(void *, int);
static void *dataTask;
static void *worker(void *x) {
    for (;;) {
        pthread_barrier_wait(&syncThreads);
        if (!task)
            break;
        task(dataTask, int(intptr_t(x)));
        pthread_barrier_wait(&syncThreads);
    }
    return nullptr;
}
static pthread_t workers[NT - 1];
static void startPool() {
    check(!pthread_barrier_init(&syncThreads, nullptr, NT));
    for (int i = 1; i < NT; i++)
        check(!pthread_create(&workers[i - 1], nullptr, worker, (void *)(intptr_t)i));
}
static void shutdownPool() {
    task = nullptr;
    pthread_barrier_wait(&syncThreads);
    for (auto t : workers)
        pthread_join(t, nullptr);
}
template <class F> static void team(F fn) {
    dataTask = &fn;
    task = [](void *p, int t) { (*static_cast<F *>(p))(t); };
    pthread_barrier_wait(&syncThreads);
    fn(0);
    pthread_barrier_wait(&syncThreads);
}
template <class F> static void par(int n, F fn) {
    team([&](int t) {
        for (int i = n * t / NT; i < n * (t + 1) / NT; i++)
            fn(i);
    });
}
constexpr int R = 12, C = 32, KP = 512, MP = 1164;
// Pack the reduction axis as successive pairs. Adjacent lanes cover independent output columns.
static H *aBlock, *bBlock[NT];
static float *acc;
static void workspace() {
    aBlock = mem<H>(MP * 12288);
    for (auto &p : bBlock)
        p = mem<H>(1024 * C);
    acc = mem<float>(MP * 12288);
}
#ifdef __x86_64__
__attribute__((target("avx512bf16"), noinline)) static void
micro(int m, int k, const H *aa, const H *bb, float *dst, bool init) {
    for (int i = 0; i < m; i += R) {
        __m512 out[R][2];
#pragma unroll
        for (int r = 0; r < R; r++)
            for (int j = 0; j < 2; j++)
                out[r][j] =
                    init ? _mm512_setzero_ps() : _mm512_load_ps(dst + (i + r) * 32 + j * 16);
        const U *a = (const U *)(aa + i * k);
        for (int q = 0; q < k / 2; q++) {
            __m512bh w0 = (__m512bh)_mm512_load_si512(bb + q * 64);
            __m512bh w1 = (__m512bh)_mm512_load_si512(bb + q * 64 + 32);
#pragma unroll
            for (int r = 0; r < R; r++) {
                __m512bh v = (__m512bh)_mm512_set1_epi32(a[q * R + r]);
                out[r][0] = _mm512_dpbf16_ps(out[r][0], v, w0);
                out[r][1] = _mm512_dpbf16_ps(out[r][1], v, w1);
            }
        }
#pragma unroll
        for (int r = 0; r < R; r++)
            for (int j = 0; j < 2; j++)
                _mm512_store_ps(dst + (i + r) * 32 + j * 16, out[r][j]);
    }
}
#else
static void micro(int m, int k, const H *aa, const H *bb, float *dst, bool init) {
    for (int i = 0; i < m; i += R)
        for (int r = 0; r < R; r += 4)
            for (int j = 0; j < C; j += 16) {
                float32x4_t out[4][4];
                for (int l = 0; l < 4; l++)
                    for (int v = 0; v < 4; v++)
                        out[l][v] =
                            init ? vdupq_n_f32(0) : vld1q_f32(dst + (i + r + l) * C + j + 4 * v);
                for (int q = 0; q < k / 2; q++)
                    for (int h = 1; h >= 0; --h) {
                        for (int v = 0; v < 4; v++) {
                            auto pair = vld2_u16(bb + (q * C + j + 4 * v) * 2);
                            auto w = vreinterpretq_f32_u32(vshll_n_u16(pair.val[h], 16));
                            for (int l = 0; l < 4; l++)
                                out[l][v] = vfmaq_n_f32(out[l][v], w,
                                                        f(aa[i * k + 2 * (q * R + r + l) + h]));
                        }
                    }
                for (int l = 0; l < 4; l++)
                    for (int v = 0; v < 4; v++)
                        vst1q_f32(dst + (i + r + l) * C + j + 4 * v, out[l][v]);
            }
}
#endif
static bool regular(const H *v, int n) {
    // Limiting both exponents to [73,185] makes every nonzero product
    // normal and an integer multiple of 2^-122, including near cancellation.
    U bad = 0;
    for (int i = 0; i < n; i++) {
        unsigned m = v[i] & 32767;
        bad |= (m != 0) & (unsigned(m - 73 * 128) >= 113 * 128);
    }
    return !bad;
}
// If one operand has a wider range, test exponent sums jointly.
// The highest/lowest nonzero unbiased sums still bound every pair.
static bool pairRange(const H *a, int m, const H *b, int n) {
    if (regular(a, m) && regular(b, n))
        return true;
    int low = 0, high = 0;
    for (int side = 0; side < 2; side++) {
        const H *v = side ? b : a;
        int lo = 255, hi = 0;
        for (int j = 0; j < (side ? n : m); j++) {
            int x = v[j] & 32767;
            if (!x)
                continue;
            int e = x >> 7;
            if (!e || e == 255)
                return false;
            if (e < lo)
                lo = e;
            if (e > hi)
                hi = e;
        }
        low += lo;
        high += hi;
    }
    return low >= 146 && high <= 370;
}
// W is row-major, either [N,K] for the primal or [K,N] for its adjoint.
// 16 input channels per gather packet. The pair sequence within one output is
// never transposed. Only different output coordinates can trade places.

static int variant = 0;
static void packed(const H *w, H *block, int k, int n, int kk, int len, int col, bool wt) {
    if (wt) {
        const U *src = (const U *)(w + col * k + kk);
        U *dst = (U *)block;
#ifdef __x86_64__
        if (variant) {
            for (int i = 0; i < C; i += 16) {
                const U *p = src + i * (k / 2);
                __m512i stride = _mm512_mullo_epi32(
                    _mm512_set1_epi32(k / 2),
                    _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0));
                for (int q = 0; q < len / 2; q++) {
                    __m512i a = _mm512_i32gather_epi32(stride, p + q, 4);
                    _mm512_store_si512(dst + q * C + i, a);
                }
            }
            return;
        }
#endif
        for (int j = 0; j < C; j++)
            for (int q = 0; q < len / 2; q++)
                dst[q * C + j] = src[j * (k / 2) + q];
    } else {
        for (int q = 0; q < len; q += 2) {
            const H *src = w + (kk + q) * n + col;
#ifdef __x86_64__
            const __m512i a = _mm512_loadu_si512(src);
            const __m512i b = _mm512_loadu_si512(src + n);
            __m512i lo = _mm512_unpacklo_epi16(a, b);
            __m512i hi = _mm512_unpackhi_epi16(a, b);
            _mm512_store_si512(
                block + q * C,
                _mm512_permutex2var_epi64(lo, _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0), hi));
            _mm512_store_si512(
                block + q * C + C,
                _mm512_permutex2var_epi64(lo, _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4), hi));
#else
            for (int j = 0; j < C; j++) {
                block[q * C + j * 2] = src[j];
                block[q * C + j * 2 + 1] = src[j + n];
            }
#endif
        }
    }
}
static void packRows(const H *x, H *dst, int k, int kk, int len, int m, int p) {
    U *a = (U *)dst + p * R * (len / 2);
    for (int r = 0; r < R; r++) {
        const U *src = (const U *)(x + small(p * R + r, m - 1) * k + kk);
        for (int j = 0; j < len / 2; j++)
            a[j * R + r] = src[j];
    }
}

static void panelMM(const H *x, const H *w, H *y, int m, int k, int n, bool wt, bool begin,
                    bool finish) {
    check(k <= 12288 && n <= 12288 && n % C == 0 && m <= 1152 && k % 128 == 0);
    const int rows = (m + R - 1) / R * R;
    const int choices[] = {512, 512, 256, 512, 256, 1024, 512, 256, 512};
    const int unit = choices[variant];
    const int chunk = variant == 6 || variant == 7 ? 1024 : variant == 8 ? 512 : 12288;
    const int tiles = (k + unit - 1) / unit;
    par((rows / R) * tiles, [&](int xpart) {
        int kk = xpart / (rows / R) * unit;
        packRows(x, aBlock + kk * rows, k, kk, small(unit, k - kk), m, xpart % (rows / R));
    });
    team([&](int tid) {
        for (int st = 0; st < n; st += chunk) {
            int stop = small(n, st + chunk);
            for (int kk = 0; kk < k; kk += unit) {
                int len = small(unit, k - kk);
                for (int col = st + tid * C; col < stop; col += C * NT) {
                    H *block = bBlock[tid];
                    packed(w, block, k, n, kk, len, col, wt);
                    float *out = acc + ((begin && finish) ? (col - st) : col) * rows;
                    const H *a = aBlock + kk * rows;
                    bool first = begin && kk == 0;
                    micro(rows, len, a, block, out, first);
                    if (finish && kk + len == k) {
                        for (int r = 0; r < m; r++)
                            for (int j = 0; j < C; j++)
                                y[r * n + col + j] = b(out[r * C + j]);
                    }
                }
            }
        }
    });
}

static double denseTime = 0;
static void mm(const H *x, const H *w, H *y, int m, int k, int n, bool wt, bool begin = true,
               bool finish = true) {
    double stamp = clock_s();
    check(m > 0 && m <= 1152 && k % 2 == 0 && n % C == 0);
    if (variant >= 3) {
        panelMM(x, w, y, m, k, n, wt, begin, finish);
        denseTime += clock_s() - stamp;
        return;
    }
    int rows = (m + R - 1) / R * R;
    int unit = variant == 2 ? 256 : KP;
    for (int base = 0; base < n; base += 12288) {
        int width = small(12288, n - base);
        for (int kk = 0; kk < k; kk += unit) {
            int len = small(unit, k - kk);
            par(rows / R, [&](int p) {
                U *a = (U *)aBlock + p * R * (len / 2);
                for (int r = 0; r < R; r++) {
                    auto src = (const U *)(x + small(p * R + r, m - 1) * k + kk);
                    for (int j = 0; j < len / 2; j++)
                        a[j * R + r] = src[j];
                }
            });
            team([&](int tid) {
                H *pack = bBlock[tid];
                for (int col = tid * C; col < width; col += C * NT) {
                    packed(w, pack, k, n, kk, len, base + col, wt);
                    float *out = acc + col * rows;
                    micro(rows, len, aBlock, pack, out, begin && kk == 0);
                    if (finish && kk + len == k) {
                        for (int r = 0; r < m; r++)
                            for (int j = 0; j < C; j++)
                                y[r * n + base + col + j] = b(out[r * C + j]);
                    }
                }
            });
        }
    }
    denseTime += clock_s() - stamp;
}
#ifdef __x86_64__
// A lane consumes a 16-bit symbol precisely on its own normalization event.
// Expand in ascending lane order, retaining the scalar input stream exactly.
__attribute__((target("avx512vbmi2,avx512vl,avx512bw,popcnt"))) static void
group16(const Byte *src, H *dst, const U *lut, const U *seed, const H *ptr) {
    __m512i state[2] = {_mm512_loadu_si512(seed), _mm512_loadu_si512(seed + 16)};
    auto mask = [](int a) { return _mm512_set1_epi32(a); };
    for (int i = 0; i < 16384; i += 32) {
        __mmask16 take[2];
        __m512i tmp[2];
#pragma unroll
        for (int j = 0; j < 2; j++) {
            auto a = state[j];
            auto sm = _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(src + i + 16 * j)));
            auto index = (a & mask(2047)) | _mm512_slli_epi32(sm & mask(64), 5);
            auto r = _mm512_i32gather_epi32(index, lut, 4);
            tmp[j] =
                _mm512_mullo_epi32(_mm512_srli_epi32(a, 11), _mm512_srli_epi32(r, 8) & mask(4095)) +
                _mm512_srli_epi32(r, 20);
            take[j] = _mm512_cmplt_epu32_mask(tmp[j], mask(65536));
            auto word = (sm & mask(127)) | _mm512_slli_epi32(sm & mask(128), 8) |
                        _mm512_slli_epi32(r & mask(255), 7);
            _mm256_storeu_si256((__m256i *)(dst + i + 16 * j), _mm512_cvtepi32_epi16(word));
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            auto in = _mm256_maskz_expandloadu_epi16(take[j], ptr);
            ptr += __builtin_popcount(take[j]);
            state[j] =
                _mm512_mask_slli_epi32(tmp[j], take[j], tmp[j], 16) | _mm512_cvtepu16_epi32(in);
        }
    }
    for (auto v : state)
        check(_mm512_cmpeq_epi32_mask(v, mask(65536)) == 65535);
}
#endif

// Inverse of capacity/dense/entropy.c, with an independent terminal state check per 16384 symbols.
static void decode(const Byte *src, H *dst, int n) {
    const U *lut = (const U *)(src + n);
    int groups = n / 16384;
    const U *off = lut + 4096;
    const U *seed = off + groups;
    par(groups, [&](int g) {
#ifdef __x86_64__
        group16(src + g * 16384, dst + g * 16384, lut, seed + 32 * g, (const H *)src + off[g]);
        return;
#endif
        U state[32];
        memcpy(state, seed + 32 * g, sizeof(state));
        const H *ptr = (const H *)src + off[g];
        for (int k = 0; k < 16384; k += 32) {
            int p = g * 16384 + k;
            for (int j = 0; j < 32; j++) {
                U a = state[j], sm = src[p + j], r = lut[((sm & 64) << 5) | (a & 2047)];
                a = (a >> 11) * ((r >> 8) & 4095) + (r >> 20);
                if (a < 65536)
                    a = (a << 16) | *ptr++;
                state[j] = a;
                dst[p + j] = (sm & 127) | ((sm & 128) << 8) | ((r & 255) << 7);
            }
        }
        for (int j = 0; j < 32; j++)
            check(state[j] == 65536);
    });
}
