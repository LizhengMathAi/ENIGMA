#pragma once
// Only independent output coordinates change owners. Each lane consumes
// reduction pairs in the exact order used by the original primitive.
#ifdef __x86_64__
template <int A, int B>
__attribute__((target("avx512bf16"), noinline)) static void
rect(int m, int k, const U *a, const U *w, float *dst, bool init) {
    for (int i = 0; i < m; i += A, a += A * k / 2) {
        __m512 acc[A][B];
#pragma unroll
        for (int r = 0; r < A; r++)
#pragma unroll
            for (int j = 0; j < B; j++)
                acc[r][j] =
                    init ? _mm512_setzero_ps() : _mm512_load_ps(dst + ((i + r) * B + j) * 16);
        for (int p = 0; p < k / 2; p++) {
            __m512bh weight[B];
#pragma unroll
            for (int j = 0; j < B; j++)
                weight[j] = (__m512bh)_mm512_load_si512(w + (p * B + j) * 16);
#pragma unroll
            for (int r = 0; r < A; r++) {
                __m512bh v = (__m512bh)_mm512_set1_epi32(a[p * A + r]);
#pragma unroll
                for (int j = 0; j < B; j++)
                    acc[r][j] = _mm512_dpbf16_ps(acc[r][j], v, weight[j]);
            }
        }
#pragma unroll
        for (int r = 0; r < A; r++)
#pragma unroll
            for (int j = 0; j < B; j++)
                _mm512_store_ps(dst + ((i + r) * B + j) * 16, acc[r][j]);
    }
}
template <int A, int B>
static void tiled(const H *x, const H *w, H *y, int m, int k, int n, bool wt, int unit, int sub) {
    constexpr int width = 16 * B;
    const int rows = (m + A - 1) / A * A;
    check(n % width == 0 && rows <= MP && k % unit == 0 && width * unit <= C * 1024);
    par(k / unit * rows / A, [&](int ix) {
        int p = ix % (rows / A), offset = ix / (rows / A) * unit;
        U *a = (U *)(aBlock + offset * rows + p * A * unit);
        for (int r = 0; r < A; r++) {
            const U *src = (const U *)(x + small(p * A + r, m - 1) * k + offset);
            for (int j = 0; j < unit / 2; j++)
                a[j * A + r] = src[j];
        }
    });
    team([&](int tid) {
        for (int st = 0; st < n; st += sub) {
            int stop = small(n, st + sub);
            for (int kk = 0; kk < k; kk += unit) {
                const auto part = (const U *)(aBlock + kk * rows);
                for (int col = st + tid * width; col < stop; col += NT * width) {
                    auto block = (U *)bBlock[tid];
                    if (wt) {
                        for (int j = 0; j < width; j += 16) {
                            const U *src = (const U *)(w + (col + j) * k + kk);
                            __m512i stride =
                                _mm512_mullo_epi32(_mm512_set1_epi32(k / 2),
                                                   _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7,
                                                                    6, 5, 4, 3, 2, 1, 0));
                            for (int p = 0; p < unit / 2; p++)
                                _mm512_store_si512(block + width * p + j,
                                                   _mm512_i32gather_epi32(stride, src + p, 4));
                        }
                    } else {
                        for (int p = 0; p < unit; p += 2)
                            for (int j = 0; j < width; j += 32) {
                                const H *src = w + (kk + p) * n + col + j;
                                auto v0 = _mm512_loadu_si512(src), v1 = _mm512_loadu_si512(src + n);
                                auto lo = _mm512_unpacklo_epi16(v0, v1),
                                     hi = _mm512_unpackhi_epi16(v0, v1);
                                _mm512_store_si512(
                                    block + p / 2 * width + j,
                                    _mm512_permutex2var_epi64(
                                        lo, _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0), hi));
                                _mm512_store_si512(
                                    block + p / 2 * width + j + 16,
                                    _mm512_permutex2var_epi64(
                                        lo, _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4), hi));
                            }
                    }
                    float *result = acc + rows * (col - st);
                    rect<A, B>(rows, unit, part, block, result, kk == 0);
                    if (kk + unit == k) {
                        for (int r = 0; r < m; r++)
                            for (int j = 0; j < width; j++)
                                y[r * n + col + j] = b(result[r * width + j]);
                    }
                }
            }
        }
    });
}
static void selectedMM(int id, const H *x, const H *w, H *y, int m, int k, int n, bool wt) {
    switch (id) {
    case 1:
        tiled<6, 4>(x, w, y, m, k, n, wt, 256, 1024);
        break;
    case 2:
        tiled<6, 4>(x, w, y, m, k, n, wt, 512, 1024);
        break;
    case 3:
        tiled<6, 4>(x, w, y, m, k, n, wt, 256, 512);
        break;
    case 4:
        tiled<14, 2>(x, w, y, m, k, n, wt, 512, 1024);
        break;
    case 5:
        tiled<12, 2>(x, w, y, m, k, n, wt, 512, 512);
        break;
    case 6:
        tiled<10, 2>(x, w, y, m, k, n, wt, 512, 1024);
        break;
    case 7:
        tiled<14, 2>(x, w, y, m, k, n, wt, 512, 512);
        break;
    default:
        check(false);
    }
}
#endif
