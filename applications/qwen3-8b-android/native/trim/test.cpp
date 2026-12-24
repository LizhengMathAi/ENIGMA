#include "graph.h"
int main() {
    startPool();
    workspace();
    variant = 6;
    constexpr int n = 17, rows = 24, K = tailK;
    H *v = mem<H>(n * K), *w0 = mem<H>(K * D), *back = mem<H>(n * D), *expected = mem<H>(n * D);
    float *prefix = mem<float>(rows * D);
    U state = 512;
    auto randval = [&]() {
        state = 1664525u * state + 1013904223u;
        return int(state >> 16) - 32768;
    };
    for (int j = 0; j < K * D; j++)
        w0[j] = b(float(randval()) * 0x1p-20f);
    for (int q = 0; q < 4; q++) {
        for (int j = 0; j < n * K; j++)
            v[j] = b(float(randval()) * ((q == 0 || (q == 1 && j / K % 2)) ? 0x1p-50f
                                         : q == 3                          ? 0x1p-30f
                                                                           : 0x1p-20f));
        for (int j = 0; j < rows * D; j++)
            prefix[j] =
                q == 3 ? 32.f + float(randval()) * 0x1p-19f : float(randval() | 1) * 0x1p-13f;
        memcpy(acc, prefix, 4 * rows * D);
        mm(v, w0, expected, n, K, D, false, false, true);
        memcpy(acc, prefix, 4 * rows * D);
        resetSeal();
        finishTail(v, w0, back, n);
        check(!memcmp(expected, back, 2 * n * D));
        if (q == 0)
            check(sealTotal == sealPass);
        if (q == 1)
            check(sealPass > 0 && sealPass < sealTotal);
        if (q == 2)
            check(sealPass == 0);
        printf("case %d passed %lld of %lld panels, %d BF16 equal\n", q, (long long)sealPass,
               (long long)sealTotal, n * D);
    }
    shutdownPool();
}
