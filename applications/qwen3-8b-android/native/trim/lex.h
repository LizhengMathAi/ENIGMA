#pragma once
#include "store.h"
// A negative gather index denotes a row supplied by an earlier representative.
// Re-expand in vocabulary order for the dual, where BF16 pair order is observable.
constexpr int headerBytes = 1 << 20;
struct LexBlock {
    int original, distinct, padded, bytes;
};
struct LexIndex {
    int magic, vocab, blocks, slots;
    LexBlock blockspec[75];
    int16_t gather[V], save[V];
};
static LexIndex *lex;
static int lfd;
static int keyRow[2048];
static void openLex() {
    lfd = inputFile("lex.bin");
    check(lfd >= 0);
    lex = (LexIndex *)mem<Byte>(headerBytes);
    direct(lfd, (Byte *)lex, headerBytes, 0);
    check(lex->magic == 0x51ab && lex->vocab == V && lex->blocks == 75 && lex->slots >= 0 &&
          lex->slots < 2048);
    int base = 0;
    memset(keyRow, -1, sizeof keyRow);
    I bytes = headerBytes;
    for (auto r : lex->blockspec) {
        check(r.original == small(2048, V - base) && r.distinct >= 0 && r.distinct <= r.original);
        check(r.padded == (r.distinct + 31) / 32 * 32 && r.bytes >= 0 && r.bytes <= 1 << 24 &&
              !(r.bytes % 4096));
        int next = 0;
        for (int t = base; t < base + r.original; t++) {
            int q = lex->gather[t], s = lex->save[t];
            if (q < 0)
                check(-q <= lex->slots && keyRow[-1 - q] >= 0);
            else
                check(q == next++);
            if (s >= 0) {
                check(s < lex->slots && q >= 0 && keyRow[s] == -1);
                keyRow[s] = t;
            }
        }
        check(next == r.distinct);
        bytes += r.bytes;
        base += r.original;
    }
    struct stat st;
    check(base == V && !fstat(lfd, &st) && st.st_size == bytes);
}
static void readLex(LexBlock r, H *dst, I &offset, bool drop) {
    if (!r.padded)
        return;
    direct(lfd, temp, r.bytes, offset);
    if (drop)
        check(!posix_fadvise(lfd, offset, r.bytes, POSIX_FADV_DONTNEED));
    double ts = clock_s();
    decode(temp, dst, r.padded * D);
    decodeTime += clock_s() - ts;
    offset += r.bytes;
}
static void expandLex(LexBlock r, H *dst, H *saved, int base) {
    // Representatives needed by other blocks are saved before any destructive scatter.
    for (int j = 0; j < r.original; j++) {
        int i = base + j, s = lex->save[i];
        if (s >= 0)
            memcpy(saved + s * D, dst + lex->gather[i] * D, D * 2);
    }
    for (int j = r.original - 1; j >= 0; j--) {
        int q = lex->gather[base + j];
        if (q == j)
            continue;
        check(q < j);
        memcpy(dst + j * D, q < 0 ? saved + (-1 - q) * D : dst + q * D, D * 2);
    }
}

// Reuse products, never reorder additions. For the terminal slab, the FP32
// partial sum already exists in the same layout as the ordinary panel kernel.
static void tailDual(const H *e, const H *w, H *back, int n, int base) {
    constexpr int width = 384;
    check(base == V - width);
    int owner[2048], representative[width];
    bool target[width] = {};
    for (int t = 0; t < bt->nt; t++) {
        int v = bt->label[t] - base;
        if (v >= 0)
            target[v] = true;
    }
    memset(owner, -1, sizeof owner);
    bool risk[MAX] = {};
    int distinct = 0;
    for (int l = 0; l < width; l++) {
        int j = l ^ 1;
        int i = base + j;
        int s = lex->gather[i] < 0 ? -1 - lex->gather[i] : lex->save[i];
        if (s < 0 || target[j]) {
            representative[j] = j;
        } else {
            if (owner[s] < 0)
                owner[s] = j;
            representative[j] = owner[s];
        }
        int ref = representative[j];
        distinct += ref == j;
        // Normal BF16 products are exact here. Bound the exponents and
        // check equality of all reused pullback scalars before the kernel.
        int minW = 256, maxW = 0;
        for (int k = 0; k < D; k++) {
            H x = w[j * D + k] & 0x7fff;
            if (!x)
                continue;
            int a = x >> 7;
            check(a < 255);
            minW = small(minW, a);
            maxW = a > maxW ? a : maxW;
        }
        for (int t = 0; t < n; t++) {
            check(e[t * width + j] == e[t * width + ref]);
            H x = e[t * width + j] & 0x7fff;
            if (!x)
                continue;
            int a = x >> 7;
            check(a < 255);
            if (!a || !minW || a + minW < 146 || a + maxW > 370)
                risk[t] = true;
        }
    }
    int fallback[MAX], nf = 0;
    printf("fallback indices");
    for (int t = 0; t < n; t++)
        if (risk[t]) {
            printf(" %d", t);
            fallback[nf++] = t;
        }
    puts("");
    const int rows = (n + R - 1) / R * R;
    for (int baseRow = 0; baseRow < nf; baseRow += R)
        for (int l = 0; l < width / 2; l++)
            for (int r = 0; r < R; r++) {
                int t = fallback[small(nf - 1, baseRow + r)];
                memcpy(aBlock + baseRow * width + 2 * (l * R + r), e + t * width + 2 * l, 4);
            }
    team([&](int tid) {
        for (int b0 = tid; b0 < D / C; b0 += NT) {
            int col = b0 * C;
            alignas(64) float coeff[width][C], product[width][C];
            for (int j = 0; j < width; j++)
                if (j == representative[j])
                    for (int k = 0; k < C; k++)
                        coeff[j][k] = f(w[j * D + col + k]);
            for (int t = 0; t < n; t++) {
                if (risk[t])
                    continue;
                alignas(64) float v[C];
                memcpy(v, acc + col * rows + t * C, 4 * C);
                for (int l = 0; l < width; l++) {
                    int j = l ^ 1, u = representative[j];
                    if (u == j) {
                        float a = f(e[t * width + j]);
                        for (int k = 0; k < C; k++)
                            product[j][k] = a * coeff[j][k];
                    }
                    for (int k = 0; k < C; k++)
                        v[k] += product[u][k];
                }
                for (int k = 0; k < C; k++)
                    back[t * D + col + k] = b(v[k]);
            }
            if (nf) {
                H *panel = bBlock[tid];
                packed(w, panel, width, D, 0, width, col, false);
                alignas(64) float patch[R * C];
                for (int j = 0; j < nf; j += R) {
                    for (int r = 0; r < R; r++) {
                        int t = fallback[small(nf - 1, j + r)];
                        memcpy(patch + r * C, acc + col * rows + t * C, C * 4);
                    }
                    micro(R, width, aBlock + j * width, panel, patch, false);
                    for (int r = 0; r < R && j + r < nf; r++)
                        for (int k = 0; k < C; k++)
                            back[fallback[j + r] * D + col + k] = b(patch[r * C + k]);
                }
            }
        }
    });
    operations += (I(n - nf) * distinct + I(nf) * width) * D;
    printf("terminal dual: %d distinct products per output, %d additions\n", distinct, width);
}
