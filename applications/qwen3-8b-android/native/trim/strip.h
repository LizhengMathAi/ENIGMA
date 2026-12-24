#pragma once
// Split the width-12288 product at physical coefficient boundaries.
// The incoming dense image is available before the masked D for dA.
// Recycle it for the masked primal after both derivatives have consumed it.
static int pairsSeen;
static double stripSeconds;
static I latentMasked;
static void stripPull(int i, H *y, H *dy) {
    double entry = clock_s();
    const int m = bt->nt;
    constexpr int K = 2048;
    check(!zeroB && strip(i) && i < L - 1 && F == 6 * K);
    H *da = image(i);
    alignas(64) V8 dh[MAX];
    const Factor &d = param[i][6];
    par(m, [&](int t) {
        V8 a = {};
        for (int k = 0; k < D; k++)
            a += d.vb[k] * (4.f * f(dX[t * D + k]));
        for (int j = 0; j < 8; j++)
            dh[t][j] = f(b(a[j]));
    });
    H *yn = norm(y, w[8]);
    H *bar[2] = {matrix(F), matrix(F)}, *out[2] = {matrix(D), matrix(D)};
    H *tile[2] = {matrix(K), matrix(K)};
    H *weight[2] = {w[0], w[0] + D * K};
    float *carry = acc;
    const bool drop = step || i >= 22;
    I skipped[NT] = {};
    for (int a = 0; a < 2; a++) {
        int z = 4 + a;
        check(tables[i * 11 + z].count == 6);
        visits[i * 11 + z]++;
        loc[z].h = savedH[i][z];
        loc[z].z = matrix(D);
        par(m, [&](int t) {
            const Byte *p = loc[z].mask + t * D / 8;
            for (int k = 0; k < D; k++)
                loc[z].z[t * D + k] =
                    b(f(yn[t * D + k]) * float((p[k / 8] >> (k % 8)) & 1) * (1.f / .95f));
        });
        absentIn[i][z] = emptyColumns(yn, m, D);
        primalRows[i][z] = dualRows[i][z] = m;
    }
    for (int s = 0; s < 6; s++) {
        int lo = s * K;
        for (int a = 0; a < 2; a++) {
            const Range &r = tables[11 * i + 4 + a].parts[s];
            check(r.len == K * D);
            loadRange(r, weight[a], drop);
            mm(yn, weight[a], tile[a], m, D, K, true);
            operations += I(m) * D * K;
            if (guarded) {
                makePairs(i, 4 + a, true, lo, K);
                par(m, [&](int t) {
                    V8 h;
                    for (int j = 0; j < 8; j++)
                        h[j] = f(loc[4 + a].h[8 * t + j]);
                    paired.apply(tile[a] + t * K, h);
                });
            }
        }
        team([&](int tid) {
            for (int t = m * tid / NT; t < m * (tid + 1) / NT; t++) {
                V8 h[2];
                for (int a = 0; a < 2; a++)
                    for (int r = 0; r < 8; r++)
                        h[a][r] = f(loc[4 + a].h[t * 8 + r]);
                const Byte *mask = loc[6].mask + (t * F + lo) / 8;
                for (int j = 0; j < K; j++) {
                    H t0 = guarded ? tile[0][t * K + j]
                                   : b(f(tile[0][t * K + j]) +
                                       4.f * f(b(sum8(param[i][4].vb[lo + j] * h[0]))));
                    H t1 = guarded ? tile[1][t * K + j]
                                   : b(f(tile[1][t * K + j]) +
                                       4.f * f(b(sum8(param[i][5].vb[lo + j] * h[1]))));
                    int at = t * F + lo + j;
                    H u = da[at];
                    bool on = mask[j / 8] & (1 << (j % 8));
                    if (on) {
                        H g = b(sum8(dh[t] * d.va[lo + j]));
                        u = b(f(u) + f(b(f(g) * (1.f / .95f))));
                        da[at] = b(f(b(f(silu[t0]) * f(t1))) * (1.f / .95f));
                    } else {
                        // No rank-8 pullback for this coordinate, nor masked primal product.
                        skipped[tid]++;
                        da[at] = 0;
                        u = b(f(u) + 0.f);
                    }
                    H g = b(f(b(f(u) * f(t1))) * deriv[t0]), v = b(f(u) * f(silu[t0]));
                    tile[0][t * K + j] = bar[0][at] = g;
                    tile[1][t * K + j] = bar[1][at] = v;
                }
            }
        });
        for (int a = 0; a < 2; a++) {
            acc = carry + (a + 1) * MP * D;
            mm(tile[a], weight[a], out[a], m, K, D, false, s == 0, s == 5);
            acc = carry;
            operations += I(m) * K * D;
        }
    }
    for (auto n : skipped)
        latentMasked += n;
    loc[6].h = savedH[i][6];
    loc[6].z = da;
    adj(i, 6, dX, da, dh);
    for (int a = 1; a >= 0; a--) {
        absentOut[i][4 + a] = emptyColumns(bar[a], m, F);
        adj(i, 4 + a, bar[a], out[a]);
    }
    plus(out[1], out[1], out[0], m * D);
    H *dy0 = normAdj(y, w[8], out[1]);
    plus(dy, dy0, dX, m * D);
    pairsSeen++;
    stripSeconds += clock_s() - entry;
}
