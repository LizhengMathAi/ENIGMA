#pragma once
#include "store.h"
#include "policy.h"
#include "compact.h"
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
#include "optimizer.h"
static Local loc[7];
static H *cuts[L + 1], *dX, *anchor[3], *savedH[L][7], *arena, *savedY[L], *savedG[L];
static H *baseQ[3], *savedU[L];
static int dict[V], dictSize, at[MAX];
static H *words, *normalized;
static bool zeroB;
// Both input batches are known. Only this prefix is independent of S_1.
static void dictionary() {
    embeds = activeRows = 0;
    if (!step) {
        words = mem<H>(MAX * D);
        normalized = mem<H>(MAX * D);
        for (const auto &input : batches)
            for (int t = 0; t < input.nt; ++t) {
                int id = input.idx[t];
                if (dict[id])
                    continue;
                check(dictSize < MAX);
                direct(efd, temp, 12288, I(id) * 8192);
                memcpy(words + dictSize * D, temp + shift, 2 * D);
                dict[id] = ++dictSize;
            }
        embeds = dictSize;
        activeRows = dictSize;
    }
    for (int t = 0; t < bt->nt; ++t) {
        at[t] = dict[bt->idx[t]] - 1;
        check(at[t] >= 0);
        memcpy(cuts[0] + t * D, words + at[t] * D, 2 * D);
    }
}
static void checkZero() {
    zeroB = true;
    for (int i = 0; i < L; i++)
        for (int z = 0; z < 7; z++) {
            const float *w = theta + param[i][z].b;
            for (int k = 0; k < dimOut[z] * 8; k++)
                if (w[k] != 0.f) {
                    zeroB = false;
                    return;
                }
        }
}
static int gateCount = 0;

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
        for (int k = 0; k < 7; k++)
            savedH[i][k] = mem<H>(MAX * 8);
        savedY[i] = mem<H>(MAX * D);
        if (i >= L - (target[0] > target[1] ? target[0] : target[1])) {
            savedG[i] = mem<H>(MAX * F);
            savedU[i] = mem<H>(MAX * F);
        }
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
        baseQ[z] = mem<H>(MAX * dimOut[z]);
    }
    arena = mem<H>(capacity);
    for (int t = 0; t < 128; t++)
        for (int j = 0; j < 64; j++) {
            float r = t * invfreq[j];
            cs[t][j] = b(cosf(r));
            sn[t][j] = b(sinf(r));
        }
}
static void prepare(int i, bool replay) {
    if (zeroB && replay)
        return;
    for (int z = 0; z < 7; z++) {
        auto &p = param[i][z];
        for (int k = 0; k < dimIn[z]; k++)
            for (int r = 0; r < 8; r++)
                p.va[k][r] = f(b(theta[p.a + r * dimIn[z] + k]));
        for (int k = 0; k < dimOut[z]; k++)
            for (int r = 0; r < 8; r++)
                p.vb[k][r] = f(b(currentB(p.b + 8 * k + r)));
    }
    par(16, [&](int j) {
        int off = bt->off[j] + i * bt->span[j];
        for (int z = 0; z < 7; z++) {
            int n = bt->n[j] * dimIn[z];
            fillBits(loc[z].mask + bt->base[j] * dimIn[z] / 8, n, off);
            off += stride(n + dimIn[z]); // original, uncropped Philox span
        }
        check(off == bt->off[j] + (i + 1) * bt->span[j]);
    });
}
static inline float sum8(V8 a) {
    return ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
}
// Preactivation equality is only used on the frozen branch. For i=0 it holds for
// equal tokens across both steps, even when the surrounding low-rank map changes.
static void primal(int i, int z, const H *x, H *y, bool rev) {

    const int m = bt->nt, d = dimIn[z], o = dimOut[z];
    if (i || z >= 3 || activeRows)
        bindOne(i, z, rev);
    int n = uniqueRows[step], save = top;
    if (!i && z < 3) {
        check(!rev);
        if (activeRows) {
            absentIn[i][z] = emptyColumns(normalized, activeRows, d);
            applied(i, z, normalized, baseQ[z], activeRows, true);
            operations += I(activeRows) * d * o;
        }
        for (int j = 0; j < m; j++)
            memcpy(y + j * o, baseQ[z] + at[j] * o, o * 2);
        savedRows += m - activeRows;
        primalRows[i][z] = activeRows;
    } else if ((zeroB && n < m) || partial(i, z)) {
        // Choose a representative among *live* members of each equivalence class.
        // An identical prefix in another sample may not have a supervised successor.
        int rank[MAX], from[MAX], take[MAX];
        memset(rank, -1, sizeof rank);
        n = 0;
        for (int t = 0; t < m; t++) {
            if (!live(i, z, t)) {
                from[t] = -1;
                continue;
            }
            int u = zeroB ? ordinal[step][t] : t;
            if (rank[u] < 0) {
                take[n] = t;
                rank[u] = n++;
            }
            from[t] = rank[u];
        }
        check(n > 0);
        H *xx = space(n * d), *v = y;
        for (int j = 0; j < n; j++)
            memcpy(xx + j * d, x + take[j] * d, d * 2);
        absentIn[i][z] = emptyColumns(xx, n, d);
        applied(i, z, xx, v, n, true);
        // Representative index never exceeds destination. Expand in reverse in place.
        for (int j = m - 1; j >= 0; j--) {
            check(from[j] <= j);
            if (from[j] < 0)
                memset(y + j * o, 0, o * 2);
            else if (from[j] != j)
                memcpy(y + j * o, v + from[j] * o, o * 2);
        }
        operations += I(n) * d * o;
        savedRows += m - n;
        primalRows[i][z] = n;
    } else {
        absentIn[i][z] = emptyColumns(x, m, d);
        applied(i, z, x, y, m, true);
        operations += I(m) * d * o;
        primalRows[i][z] = m;
    }
    top = save;
}

#include "pair.h"
static H *project(int i, int z, const H *x, bool replay) {
    const int m = bt->nt, d = dimIn[z], o = dimOut[z];
    auto &s = loc[z];
    const auto &p = param[i][z];
    const bool bottom = i == 0 && z < 3;
    const bool keepG = stash(i, z);
    const bool keep = bottom || z == 6 || z == 3 || keepG;
    H *y = (bottom             ? anchor[z]
            : keepG            ? (z == 4 ? savedG[i] : savedU[i])
            : (replay && keep) ? nullptr
                               : matrix(o));
    s.h = savedH[i][z];
    if (!replay || !keep)
        primal(i, z, x, y, replay);
    if (zeroB && replay)
        return y;
    bool formH = !replay;
    if (guarded && !zeroB && !(replay && keep))
        makePairs(i, z, replay, 0, o);
    // C and D have no other consumers after their factor reductions begin.
    s.z = replay && !zeroB ? (z == 6 || z == 3 ? const_cast<H *>(x) : matrix(d)) : nullptr;
    par(m, [&](int t) {
        if (!live(i, z, t)) {
            if (s.z)
                memset(s.z + t * d, 0, d * 2);
            if (formH)
                memset(s.h + t * 8, 0, 16);
            return;
        }
        const Byte *mask = s.mask + t * d / 8;
        V8 h = {};
        for (int k = 0; k < d; k++) {
            H u = b(f(x[t * d + k]) * float((mask[k / 8] >> (k % 8)) & 1) * (1.f / .95f));
            if (s.z)
                s.z[t * d + k] = u;
            if (formH)
                h += p.va[k] * f(u);
        }
        for (int r = 0; r < 8; r++) {
            if (formH)
                s.h[t * 8 + r] = b(h[r]);
            h[r] = f(s.h[t * 8 + r]);
        }
        if (zeroB || (replay && keep))
            return;
        if (guarded) {
            paired.apply(y + t * o, h);
            return;
        }
        for (int k = 0; k < o; k++)
            y[t * o + k] = b(f(y[t * o + k]) + 4.f * f(b(sum8(p.vb[k] * h))));
    });

    return y;
}

// For E whose row support lies inside J, EW = J^T ((JE)W).
// Validate structural zeros before discarding them, including the singleton cases.
static void dual(int i, int z, const H *dy, H *dx) {

    int m = bt->nt, d = dimIn[z], o = dimOut[z];
    if (!partial(i, z)) {
        absentOut[i][z] = emptyColumns(dy, m, o);
        applied(i, z, dy, dx, m, false);
        operations += I(m) * d * o;
        dualRows[i][z] = m;
        return;
    }
    int save = top, n = 0;
    int map[MAX];
    for (int t = 0; t < m; t++)
        map[t] = live(i, z, t) ? n++ : -1;
    check(n > 0);
    H *g = space(o * n), *v = dx;
    par(m, [&](int t) {
        if (map[t] >= 0)
            memcpy(g + map[t] * o, dy + t * o, 2 * o);
        else {
            unsigned bits = 0;
            for (int k = 0; k < o; k++)
                bits |= dy[t * o + k];
            check((bits & 0x7fff) == 0);
        }
    });
    absentOut[i][z] = emptyColumns(g, n, o);
    applied(i, z, g, v, n, false);
    for (int t = m - 1; t >= 0; t--) {
        if (map[t] < 0)
            memset(dx + t * d, 0, 2 * d);
        else if (map[t] != t)
            memcpy(dx + t * d, v + map[t] * d, 2 * d);
    }
    top = save;
    dualRows[i][z] = n;
    operations += I(n) * o * d;
    masksSkipped += m - n;
}
static H *image(int i) {
    if (i != L - 1 || !carryDown())
        bindOne(i, 6, true);
    H *dx = matrix(F);
    dual(i, 6, dX, dx);
    return dx;
}
static H *pullContext(int i, const H *dy, V8 *dh) {
    const Factor &p = param[i][3];
    int m = bt->nt;
    H *dx = matrix(D);
    bindOne(i, 3, true);
    dual(i, 3, dy, dx);
    if (zeroB)
        return dx;
    par(m, [&](int t) {
        V8 a = {};
        for (int k = 0; k < D; k++)
            a += p.vb[k] * (4.f * f(dy[t * D + k]));
        for (int r = 0; r < 8; r++)
            dh[t][r] = f(b(a[r]));
        const Byte *mask = loc[3].mask + t * D / 8;
        for (int k = 0; k < D; k++) {
            float r = f(b(sum8(dh[t] * p.va[k])));
            H &v = dx[t * D + k];
            v = b(f(v) + f(b(r * float((mask[k / 8] >> (k % 8)) & 1) * (1.f / .95f))));
        }
    });
    return dx;
}

static H *adj(int i, int z, const H *dy, H *ready = nullptr, const V8 *earlyH = nullptr) {
    const Factor &p = param[i][z];
    const Local &s = loc[z];
    int m = bt->nt, d = dimIn[z], o = dimOut[z];
    bool bottom = i == 0 && z < 3;
    H *dx = ready ? ready : (bottom ? nullptr : matrix(d));
    if (!ready && !bottom) {
        if (z == 3 || stash(i, z))
            bindOne(i, z, true);
        dual(i, z, dy, dx);
    }
    alignas(64) V8 h[MAX], dh[MAX];
    par(m, [&](int t) {
        if (zeroB || earlyH) {
            if (!zeroB)
                dh[t] = earlyH[t];
            for (int r = 0; r < 8; r++)
                h[t][r] = f(s.h[8 * t + r]);
            return;
        }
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
    // Anonymous gradient pages read as positive zero on the first A side.
    int kept[MAX], begin[17] = {};
    for (int j = 0; j < 16; j++) {
        begin[j + 1] = begin[j];
        for (int t = bt->base[j]; t < bt->base[j + 1]; t++)
            if (live(i, z, t))
                kept[begin[j + 1]++] = t;
    }
    for (int side = int(zeroB); side < 2; side++) {
        int width = side ? o : d;
        const H *src = side ? dy : s.z;
        V8 *vec = side ? h : dh;
        float scale = side ? 4.f : 1.f;
        par(width / 8, [&](int block) {
            V8 total[8] = {};
            for (int j = 0; j < 16; j++) {
                V8 vals[8] = {};
                for (int pos = begin[j]; pos < begin[j + 1]; pos++) {
                    const int t = kept[pos];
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
