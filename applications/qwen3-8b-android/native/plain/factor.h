#pragma once
#include "store.h"
static float *theta, *grad, *first, *second, invfreq[64];
using V8 = float __attribute__((vector_size(32)));
struct Factor {
    int a, b;
    V8 *va, *vb;
};
struct Local {
    H *z, *h;
    Byte *mask;
};
static Factor param[L][7];
static Local loc[7];
static H *cuts[L + 1], *dX, *anchor[3], *anchorH[3], *downH[L], *arena;
static H cs[128][64], sn[128][64];
static int top;
constexpr int capacity = MAX * D * 66;
static H *space(int n) {
    int p = top;
    top += (n + 31) & ~31;
    check(top <= capacity);
    return arena + p;
}
static H *matrix(int width) { return space(bt->nt * width); }
static void initParams() {
    theta = mem<float>(NP);
    grad = mem<float>(NP);
    first = mem<float>(NP);
    second = mem<float>(NP);
    FILE *fp = fopen("init.bin", "rb");
    check(fp);
    rd(fp, theta, 4 * NP);
    rd(fp, invfreq, 256);
    check(fgetc(fp) == EOF);
    fclose(fp);
    memset(first, 0, NP * 4);
    memset(second, 0, NP * 4);
    int p = 0;
    for (int i = 0; i < L; i++) {
        for (int z = 0; z < 7; z++) {
            Factor &a = param[i][z];
            a.a = p;
            p += 8 * dimIn[z];
            a.b = p;
            p += 8 * dimOut[z];
        }
        downH[i] = mem<H>(MAX * 8);
    }
    check(p == NP);
    for (int z = 0; z < 7; z++) {
        // Factor buffers are scratch shared across indices.
        auto a = mem<V8>(dimIn[z]), b0 = mem<V8>(dimOut[z]);
        for (int i = 0; i < L; i++) {
            param[i][z].va = a;
            param[i][z].vb = b0;
        }
        loc[z].mask = mem<Byte>(MAX * dimIn[z] / 8);
    }
    for (auto &p : cuts)
        p = mem<H>(MAX * D);
    dX = mem<H>(MAX * D);
    for (int z = 0; z < 3; z++) {
        anchor[z] = mem<H>(MAX * dimOut[z]);
        anchorH[z] = mem<H>(MAX * 8);
    }
    arena = mem<H>(capacity);
    for (int t = 0; t < 128; t++)
        for (int j = 0; j < 64; j++) {
            float r = t * invfreq[j];
            cs[t][j] = b(cosf(r));
            sn[t][j] = b(sinf(r));
        }
}
static void prepare(int i) {
    for (int z = 0; z < 7; z++) {
        auto &p = param[i][z];
        for (int k = 0; k < dimIn[z]; k++)
            for (int r = 0; r < 8; r++)
                p.va[k][r] = f(b(theta[p.a + r * dimIn[z] + k]));
        for (int k = 0; k < dimOut[z]; k++)
            for (int r = 0; r < 8; r++)
                p.vb[k][r] = f(b(theta[p.b + 8 * k + r]));
    }
    par(16, [&](int j) {
        int off = bt->off[j] + i * bt->span[j];
        for (int z = 0; z < 7; z++) {
            int n = bt->n[j] * dimIn[z];
            fillBits(loc[z].mask + bt->base[j] * dimIn[z] / 8, n, off);
            off += stride(n);
        }
        check(off == bt->off[j] + (i + 1) * bt->span[j]);
    });
}
static inline float sum8(V8 a) {
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}
static H *project(int i, int z, const H *x, bool replay) {
    int m = bt->nt, d = dimIn[z], o = dimOut[z];
    const auto &p = param[i][z];
    auto &s = loc[z];
    bool kept = route < 2 && replay && (z == 6 || (!i && z < 3));
    H *y = kept ? (z == 6 ? nullptr : anchor[z]) : matrix(o);
    s.z = matrix(d);
    s.h = kept ? (z == 6 ? downH[i] : anchorH[z]) : matrix(8);
    if (!kept)
        mm(x, w[z], y, m, d, o, true);
    par(m, [&](int t) {
        H *zz = s.z + t * d;
        const Byte *mask = s.mask + t * d / 8;
        for (int k = 0; k < d; k++)
            zz[k] = b(f(x[t * d + k]) * float((mask[k / 8] >> (k % 8)) & 1) * (1.f / .95f));
        if (kept)
            return;
        V8 h = {};
        for (int k = 0; k < d; k++)
            h += p.va[k] * f(zz[k]);
        for (int k = 0; k < 8; k++) {
            s.h[8 * t + k] = b(h[k]);
            h[k] = f(s.h[8 * t + k]);
        }
        for (int k = 0; k < o; k++)
            y[t * o + k] = b(f(y[t * o + k]) + 4.f * f(b(sum8(p.vb[k] * h))));
    });
    if (route < 2 && !replay) {
        if (z == 6)
            memcpy(downH[i], s.h, 16 * m);
        if (i == 0 && z < 3) {
            memcpy(anchor[z], y, m * o * 2);
            memcpy(anchorH[z], s.h, m * 16);
        }
    }
    return y;
}
// Recover only causal predecessors. Reinsert exact zero rows before local consumers.
static H *image(int i) {
    int m = bt->nt, active = 0, ids[MAX];
    for (int j = 0; j < 16; j++) {
        int end = bt->base[j + 1] - 1;
        for (int t = bt->base[j]; t < end; t++)
            if (i < L - 1 || bt->label[t + 1] != -100)
                ids[active++] = t;
    }
    check(active == (i == L - 1 ? bt->ns : m - 16));
    H *dx = matrix(F);
    int save = top;
    H *g = matrix(D), *v = matrix(F);
    for (int t = 0; t < active; t++)
        memcpy(g + t * D, dX + ids[t] * D, D * 2);
    mm(g, w[6], v, active, D, F, false);
    memset(dx, 0, m * F * 2);
    for (int t = 0; t < active; t++)
        memcpy(dx + ids[t] * F, v + t * F, 2 * F);
    top = save;
    return dx;
}
static H *adj(int i, int z, const H *dy, H *ready = nullptr) {
    const Factor &p = param[i][z];
    const Local &s = loc[z];
    int m = bt->nt, d = dimIn[z], o = dimOut[z];
    bool bottom = route < 2 && i == 0 && z < 3;
    H *dx = ready ? ready : (bottom ? nullptr : matrix(d));
    if (!ready && !bottom)
        mm(dy, w[z], dx, m, o, d, false);
    alignas(64) V8 h[MAX], dh[MAX];
    par(m, [&](int t) {
        V8 a = {};
        for (int k = 0; k < o; k++)
            a += p.vb[k] * (4.f * f(dy[t * o + k]));
        for (int r = 0; r < 8; r++) {
            dh[t][r] = f(b(a[r]));
            h[t][r] = f(s.h[t * 8 + r]);
        }
        if (bottom)
            return;
        const Byte *mask = s.mask + t * d / 8;
        for (int k = 0; k < d; k++) {
            float r = f(b(sum8(dh[t] * p.va[k])));
            H &v = dx[t * d + k];
            v = b(f(v) + f(b(r * float((mask[k / 8] >> (k % 8)) & 1) * (1.f / .95f))));
        }
    });
    // Each factor gradient is rounded once per microbatch, then accumulated in FP32 in original
    // order.
    for (int side = 0; side < 2; side++) {
        int width = side ? o : d;
        const H *src = side ? dy : s.z;
        V8 *vec = side ? h : dh;
        float scale = side ? 4.f : 1.f;
        par(width / 8, [&](int block) {
            V8 total[8] = {};
            for (int j = 0; j < 16; j++) {
                V8 vals[8] = {};
                for (int t = bt->base[j]; t < bt->base[j + 1]; t++) {
                    const H *a = src + t * width + 8 * block;
#pragma unroll
                    for (int k = 0; k < 8; k++)
                        vals[k] += vec[t] * (scale * f(a[k]));
                }
                for (int k = 0; k < 8; k++)
                    for (int r = 0; r < 8; r++)
                        total[k][r] += f(b(vals[k][r]));
            }
            for (int k = 0; k < 8; k++)
                for (int r = 0; r < 8; r++) {
                    int a = block * 8 + k;
                    grad[side ? (p.b + a * 8 + r) : (p.a + r * d + a)] = total[k][r];
                }
        });
    }
    return dx;
}
