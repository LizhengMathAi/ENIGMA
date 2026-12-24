#pragma once
#include "kernels.h"
// CUDA anchor (84 SM x 1536 threads). Every input is a contiguous multiple of four floats.
constexpr int THREADS = 84 * 1536;
static int stride(int elements) { return 4 * ((elements + 4 * THREADS - 1) / (4 * THREADS)); }
static inline U keep(U x) { return float(x) * 0x1p-32f + 0x1p-33f < 0.95f; }
static inline U draw(U counter, U lane) {
    U a = counter, c = lane, b = 0, d = 0, l = 142, h = 0;
    for (int j = 0; j < 10; j++) {
        uint64_t x = uint64_t(0xd2511f53u) * a, y = uint64_t(0xcd9e8d57u) * c;
        a = (y >> 32) ^ b ^ l;
        b = U(y);
        c = (x >> 32) ^ d ^ h;
        d = U(x);
        l += 0x9e3779b9u;
        h += 0xbb67ae85u;
    }
    return keep(a) | (keep(b) << 1) | (keep(c) << 2) | (keep(d) << 3);
}
static void fillBits(Byte *mask, int n, int off) {
    check(n % 8 == 0 && off % 4 == 0);
    for (int first = 0; first < n / 4; first += THREADS) {
        int end = small(THREADS, n / 4 - first) / 2;
        U q = off / 4 + first / THREADS;
#pragma clang loop vectorize(enable)
        for (int t = 0; t < end; t++) {
            mask[first / 2 + t] = draw(q, t * 2) | (draw(q, t * 2 + 1) << 4);
        }
    }
}
