#include "lex.h"
#pragma once
#include "factor.h"
#include "seal.h"
static float rho(const H *x, int d) {
    float s[16] = {};
    for (int k = 0; k < d; k++)
        s[k % 16] += f(x[k]) * f(x[k]);
    float u = 0;
    for (float a : s)
        u += a;
    return 1.f / sqrtf(1e-6f + u / d);
}
static H *norm(const H *x, const H *weight, int width = D, int size = D) {
    H *y = matrix(width);
    par(bt->nt * width / size, [&](int i) {
        const H *p = x + i * size;
        float r = rho(p, size);
        for (int k = 0; k < size; k++)
            y[i * size + k] = b(f(weight[k]) * f(b(f(p[k]) * r)));
    });
    return y;
}
static H *normAdj(const H *x, const H *weight, const H *dy, int width = D, int size = D) {
    H *out = matrix(width);
    par(bt->nt * width / size, [&](int i) {
        const H *p = x + i * size;
        float r = rho(p, size);
        float v[16] = {};
        for (int k = 0; k < size; k++) {
            H q = b(f(dy[i * size + k]) * f(weight[k]));
            out[i * size + k] = q;
            v[k % 16] += f(q) * f(p[k]);
        }
        float a = 0;
        for (float u : v)
            a += u;
        a *= -r * r * r / size;
        for (int k = 0; k < size; k++)
            out[i * size + k] = b(f(out[i * size + k]) * r + a * f(p[k]));
    });
    return out;
}
static void rotary(H *p, int width, bool reverse) {
    par(16, [&](int j) {
        for (int t = 0; t < bt->n[j]; t++)
            for (int base = 0; base < width; base += 128) {
                H *x = p + (bt->base[j] + t) * width + base;
                for (int k = 0; k < 64; k++) {
                    float u = f(x[k]), v = f(x[k + 64]), c = f(cs[t][k]),
                          s = f(sn[t][k]) * (reverse ? -1.f : 1.f);
                    x[k] = b(f(b(u * c)) - f(b(v * s)));
                    x[k + 64] = b(f(b(v * c)) + f(b(u * s)));
                }
            }
    });
}
// Independent samples, 32 query heads, 8 shared key/value heads. Explicit causal range.
static inline float dot(const H *a, const H *c) {
    float s[16] = {};
    for (int k = 0; k < 128; k++)
        s[k % 16] += f(a[k]) * f(c[k]);
    float v = 0;
    for (float t : s)
        v += t;
    return v;
}
static void attention(int layer, const H *q, const H *k, const H *v, H *ctx, const H *dc = nullptr,
                      H *dq = nullptr, H *dk = nullptr, H *dv = nullptr) {
    constexpr float scale = 0.08838834764831845f;
    par(16 * 8, [&](int u) {
        int j = u / 8, head = u % 8, n = bt->n[j], st = bt->base[j];
        int origin = st * 1024 + head * 128;
        alignas(64) float sumK[128 * 128], sumV[128 * 128], partK[128 * 128], partV[128 * 128];
        if (dc) {
            memset(sumK, 0, n * 128 * 4);
            memset(sumV, 0, n * 128 * 4);
        }
        for (int g = 0; g < 4; g++) {
            if (dc) {
                memset(partK, 0, n * 128 * 4);
                memset(partV, 0, n * 128 * 4);
            }
            for (int t = 0; t < n; t++) {
                int pos = (st + t) * D + (head * 4 + g) * 128;
                if (!live(layer, 0, st + t)) {
                    if (t == 0 && live(layer, 3, st + t)) {
                        // Softmax of one finite argument equals one. Its Jacobian is zero.
                        if (ctx)
                            memcpy(ctx + pos, v + origin, 2 * 128);
                        if (dc)
                            for (int r = 0; r < 128; r++)
                                partV[r] = f(dc[pos + r]);
                    } else {
                        if (ctx)
                            memset(ctx + pos, 0, 2 * 128);
                        if (dc)
                            for (int r = 0; r < 128; r++)
                                check(!(dc[pos + r] & 0x7fff));
                    }
                    if (dc)
                        memset(dq + pos, 0, 2 * 128);
                    continue;
                }
                float prob[128], dprob[128], a[128] = {}, mx = -INFINITY, s = 0;
                for (int l = 0; l <= t; l++) {
                    prob[l] = dot(q + pos, k + origin + 1024 * l) * scale;
                    mx = fmaxf(mx, prob[l]);
                }
                for (int l = 0; l <= t; l++) {
                    prob[l] = expf(prob[l] - mx);
                    s += prob[l];
                }
                for (int l = 0; l <= t; l++)
                    prob[l] /= s;
                if (ctx) {
                    for (int l = 0; l <= t; l++) {
                        const H *vv = v + origin + 1024 * l;
                        float p = prob[l];
                        for (int r = 0; r < 128; r++)
                            a[r] += p * f(vv[r]);
                    }
                    for (int r = 0; r < 128; r++)
                        ctx[pos + r] = b(a[r]);
                }
                if (dc) {
                    memset(a, 0, sizeof a);
                    float dsum = 0;
                    for (int l = 0; l <= t; l++) {
                        dprob[l] = dot(dc + pos, v + origin + 1024 * l);
                        dsum += prob[l] * dprob[l];
                    }
                    for (int l = 0; l <= t; l++) {
                        float ds = prob[l] * (dprob[l] - dsum) * scale;
                        const H *kk = k + origin + 1024 * l;
                        for (int r = 0; r < 128; r++) {
                            a[r] += ds * f(kk[r]);
                            partK[l * 128 + r] += ds * f(q[pos + r]);
                            partV[l * 128 + r] += prob[l] * f(dc[pos + r]);
                        }
                    }
                    for (int r = 0; r < 128; r++)
                        dq[pos + r] = b(a[r]);
                }
            }
            if (dc)
                for (int r = 0; r < n * 128; r++) {
                    sumK[r] += f(b(partK[r]));
                    sumV[r] += f(b(partV[r]));
                }
        }
        if (dc)
            for (int l = 0; l < n; l++)
                for (int r = 0; r < 128; r++) {
                    dk[origin + l * 1024 + r] = b(sumK[l * 128 + r]);
                    dv[origin + l * 1024 + r] = b(sumV[l * 128 + r]);
                }
    });
}
static void plus(H *y, const H *a, const H *c, int n) {
    par(n / 128, [&](int block) {
        for (int i = block * 128; i < (block + 1) * 128; i++)
            y[i] = b(f(a[i]) + f(c[i]));
    });
}
// Complete BF16 domain: preserve the exact scalar operation order used in plain.
static H silu[65536];
static float deriv[65536];
static void tablesForGate() {
    for (int i = 0; i < 65536; i++) {
        float v = f(i), d = 1.f + expf(-v), p = 1.f / d;
        silu[i] = b(v / d);
        deriv[i] = p * (1.f + v * (1.f - p));
    }
}

#include "strip.h"
static void block(int i, bool rev) {
    const int m = bt->nt;
    prepare(i, rev);
    const H *x = cuts[i];
    H *y = savedY[i], *dy = matrix(D);
    // Dependency split at Y. The cotangent of Y exists before Q, K, V or C
    // have been regenerated. They can reuse the entire expansion arena.
    if (rev && strip(i)) {
        int split = top;
        stripPull(i, y, dy);
        top = split;
    } else if (rev) {
        int split = top;
        H *da = image(i);
        H *yn = norm(y, w[8]);
        H *g = project(i, 4, yn, true), *u = project(i, 5, yn, true),
          *a = zeroB ? nullptr : matrix(F);
        if (!zeroB)
            par(m, [&](int t) {
                for (int j = t * F; j < (t + 1) * F; j++)
                    a[j] = b(f(silu[g[j]]) * f(u[j]));
            });
        // dB needs the masked factor input even when the dense output is dead.
        project(i, 6, a, true);
        adj(i, 6, dX, da);
        par(m, [&](int t) {
            for (int j = t * F; j < (t + 1) * F; j++) {
                H t0 = g[j], t1 = u[j];
                g[j] = b(f(b(f(da[j]) * f(t1))) * deriv[t0]);
                u[j] = b(f(da[j]) * f(silu[t0]));
            }
        });
        H *uy = adj(i, 5, u), *gy = adj(i, 4, g);
        plus(uy, uy, gy, m * D);
        H *dy0 = normAdj(y, w[8], uy);
        plus(dy, dy0, dX, m * D);
        top = split;
    }
    H *xn;
    if (i) {
        xn = norm(x, w[7]);
    } else {
        if (!rev && !step) {
            par(dictSize, [&](int t) {
                const H *p = words + t * D;
                float r = rho(p, D);
                for (int j = 0; j < D; ++j)
                    normalized[t * D + j] = b(f(w[7][j]) * f(b(f(p[j]) * r)));
            });
        }
        xn = matrix(D);
        for (int t = 0; t < m; ++t)
            memcpy(xn + t * D, normalized + at[t] * D, 2 * D);
    }
    H *q0 = project(i, 0, xn, rev), *k0 = project(i, 1, xn, rev), *v = project(i, 2, xn, rev);
    H *q = norm(q0, w[9], D, 128), *k = norm(k0, w[10], 1024, 128);
    rotary(q, D, false);
    rotary(k, 1024, false);
    H *c = zeroB && rev ? nullptr : matrix(D);
    if (!rev) {
        attention(i, q, k, v, c);
        H *o = project(i, 3, c, false);
        plus(y, o, x, m * D);
        top = 0;
        H *yn = norm(y, w[8]);
        H *g = project(i, 4, yn, false), *u = project(i, 5, yn, false);
        H *prod = stash(i, 5) ? matrix(F) : u;
        par(m, [&](int t) {
            for (int j = t * F; j < (t + 1) * F; j++)
                prod[j] = b(f(silu[g[j]]) * f(u[j]));
        });
        H *last = project(i, 6, prod, false);
        plus(cuts[i + 1], y, last, m * D);
        return;
    }
    // The input pullback depends on the incoming cotangent, A, B, M and W.
    // Its own projection input becomes necessary only for the parameter reductions.
    alignas(64) V8 earlyH[MAX];
    H *dc = pullContext(i, dy, earlyH);
    H *dq = matrix(D), *dk = matrix(1024), *dv = matrix(1024);
    attention(i, q, k, v, zeroB ? nullptr : c, dc, dq, dk, dv);
    project(i, 3, c, true);
    adj(i, 3, dy, dc, earlyH);
    rotary(dq, D, true);
    rotary(dk, 1024, true);
    H *dfq = normAdj(q0, w[9], dq, D, 128), *dfk = normAdj(k0, w[10], dk, 1024, 128);
    H *vx = adj(i, 2, dv), *kx = adj(i, 1, dfk), *qx = adj(i, 0, dfq);
    if (i) {
        plus(vx, vx, kx, m * D);
        plus(vx, vx, qx, m * D);
        H *dx = normAdj(x, w[7], vx);
        plus(dX, dy, dx, m * D);
    }
}

static double losses[16];
static void objective() {
    bind(396, finalNorm, D, false);
    H *head = w[5];
    // Release windows whose last consumer was in the forward traversal.
    check(!madvise(w[5], 2 * D * F, MADV_DONTNEED));
    if (!carryDown())
        check(!madvise(w[0], 2 * D * F, MADV_DONTNEED));
    check(!madvise(arena, 2 * capacity, MADV_DONTNEED));
    check(!madvise(acc, 4 * MP * F, MADV_DONTNEED));
    check(!madvise(aBlock, 2 * MP * F, MADV_DONTNEED));
    int m = bt->nt, sel[MAX], owner[MAX], n = 0;
    H *x = cuts[L], *y = norm(x, finalNorm), *z = matrix(D);
    for (int j = 0; j < 16; j++) {
        losses[j] = 0;
        for (int t = bt->base[j]; t < bt->base[j + 1]; t++) {
            if (bt->label[t] == -100)
                continue;
            sel[n] = t;
            owner[n] = j;
            memcpy(z + n * D, y + t * D, D * 2);
            n++;
        }
    }
    check(n == bt->ns);
    H *back = matrix(D);
    H *score = mem<H>(I(n) * V);
    // F times only the representative rows. Preserve all labels and all softmax terms.
    if (!step)
        openLex();
    int base = 0;
    I offset = headerBytes;
    H *tile = matrix(2048);
    visits[397]++;
    for (auto r : lex->blockspec) {
        readLex(r, head, offset, false);
        if (r.padded)
            mm(z, head, tile, n, D, r.padded, true);
        operations += I(n) * D * r.padded;
        if (r.distinct == r.original) {
            for (int t = 0; t < n; t++)
                memcpy(score + t * V + base, tile + t * r.padded, r.original * 2);
        } else {
            par(n, [&](int t) {
                H *row = score + t * V;
                for (int k = base; k < base + r.original; k++) {
                    int q = lex->gather[k];
                    row[k] = q < 0 ? row[keyRow[-1 - q]] : tile[t * r.padded + q];
                }
            });
        }
        base += r.original;
    }
    check(base == V);
    double loss[MAX];
    team([&](int id) {
        float *tmp = mem<float>(V);
        for (int r = id; r < n; r += NT) {
            int j = owner[r], t = sel[r];
            H *row = score + r * V;
            int label = bt->label[t];
            float mx = -INFINITY;
            for (int l = 0; l < V; l++)
                mx = fmaxf(mx, f(row[l]));
            double den = 0;
            for (int l = 0; l < V; l++) {
                tmp[l] = expf(f(row[l]) - mx);
                den += tmp[l];
            }
            loss[r] = mx + logf(float(den)) - f(row[label]);
            float scale = (float(bt->sup[j]) / bt->ns) / bt->sup[j];
            for (int l = 0; l < V; l++)
                row[l] = b((tmp[l] / float(den) - (l == label)) * scale);
        }
        free(tmp);
    });
    for (int r = 0; r < n; r++)
        losses[owner[r]] += loss[r];
    for (int j = 0; j < 16; j++)
        losses[j] = float(losses[j] / bt->sup[j]) * (float(bt->sup[j]) / bt->ns);
    // The equality of two coefficient rows does not allow us to round a combined
    // probability before the dot product. Keep one evolving FP32 accumulator.
    H *saved = mem<H>(small(2048, lex->slots + 1) * D);
    base = 0;
    offset = headerBytes;
    visits[397]++;
    for (auto r : lex->blockspec) {
        readLex(r, head, offset, true);
        expandLex(r, head, saved, base);
        for (int t = 0; t < n; t++)
            memcpy(tile + t * r.original, score + t * V + base, 2 * r.original);
        if (base + r.original == V) {
            double ts = clock_s();
            if (guarded) {
                check(r.original == tailK);
                finishTail(tile, head, back, n);
            } else
                tailDual(tile, head, back, n, base);
            denseTime += clock_s() - ts;
        } else {
            mm(tile, head, back, n, r.original, D, false, base == 0, false);
            operations += I(n) * D * r.original;
        }
        base += r.original;
    }
    check(base == V);
    free(saved);
    free(score);
    memset(y, 0, m * D * 2);
    for (int r = 0; r < n; r++)
        memcpy(y + sel[r] * D, back + r * D, D * 2);
    H *out = normAdj(x, finalNorm, y);
    memcpy(dX, out, m * D * 2);
}
