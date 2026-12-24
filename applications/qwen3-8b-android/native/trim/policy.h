#pragma once
#include "tiling.h"
static int plans[4] = {0, 0, 1, 3};
static void applied(int i, int z, const H *x, H *y, int m, bool wt) {
    const H *a = coeff(i, z);
    int k = wt ? dimIn[z] : dimOut[z], n = wt ? dimOut[z] : dimIn[z];
#ifdef __x86_64__
    int tile = plans[2 * int(!wt) + int(k == F)];
    if (tile && ((k == F && n == D) || (k == D && n == F))) {
        double t = clock_s();
        selectedMM(tile, x, a, y, m, k, n, wt);
        denseTime += clock_s() - t;
    } else
#endif
        mm(x, a, y, m, k, n, wt);
}
