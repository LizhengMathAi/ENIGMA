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
    aBlock = mem<H>(MP * KP);
    for (auto &p : bBlock)
        p = mem<H>(KP * C);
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
// W is row-major, either [N,K] for the primal or [K,N] for its adjoint.
static void mm(const H *x, const H *w, H *y, int m, int k, int n, bool wt) {
    check(m > 0 && m <= 1152 && k % 2 == 0 && n % C == 0);
    int rows = (m + R - 1) / R * R;
    for (int base = 0; base < n; base += 12288) {
        int width = small(12288, n - base);
        for (int kk = 0; kk < k; kk += KP) {
            int len = small(KP, k - kk);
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
                    if (wt) {
                        for (int j = 0; j < C; j++) {
                            auto src = (const U *)(w + (base + col + j) * k + kk);
                            for (int q = 0; q < len / 2; q++)
                                ((U *)pack)[q * C + j] = src[q];
                        }
                    } else {
                        for (int q = 0; q < len; q += 2) {
                            const H *src = w + (kk + q) * n + base + col;
                            for (int j = 0; j < C; j++) {
                                pack[q * C + j * 2] = src[j];
                                pack[q * C + j * 2 + 1] = src[j + n];
                            }
                        }
                    }
                    float *out = acc + col * rows;
                    micro(rows, len, aBlock, pack, out, kk == 0);
                    if (kk + len == k) {
                        for (int r = 0; r < m; r++)
                            for (int j = 0; j < C; j++)
                                y[r * n + base + col + j] = b(out[r * C + j]);
                    }
                }
            });
        }
    }
}
// Inverse of capacity/dense/entropy.c, with an independent terminal state check per 16384 symbols.
static void decode(const Byte *src, H *dst, int n) {
    const U *lut = (const U *)(src + n);
    int groups = n / 16384;
    const U *off = lut + 4096;
    const U *seed = off + groups;
    par(groups, [&](int g) {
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
