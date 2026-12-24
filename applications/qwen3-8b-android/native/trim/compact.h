#pragma once
// Lossless checkpoint. Per 4096 words: 8 exact sign+fraction bits,
// 4-bit exponent relative to the sampled exponent mean and an escape stream.
static I rawBytes, encodedBytes;
struct Cut {
    static constexpr int chunk = 4096;
    Byte *data[NT];
    int count[NT];
    int width, rows;
    bool prefix;
    void save(H *ptr, int d, bool merge) {
        width = d;
        prefix = merge && !step;
        rows = prefix ? uniqueRows[step] : bt->nt;
        check(d % chunk == 0);
        rawBytes += I(bt->nt) * d * 2;
        int tiles = rows * (d / chunk);
        team([&](int id) {
            int start = tiles * id / NT, stop = tiles * (id + 1) / NT;
            check(!data[id]);
            auto n = I(stop - start) * (chunk * 5 / 2 + 1);
            Byte *p = data[id] = mem<Byte>(n);
            for (int j = start; j < stop; j++) {
                int t = j / (d / chunk);
                auto x = ptr + (prefix ? rep[step][t] : t) * d + j % (d / chunk) * chunk;
                int sum = 0;
                for (int k = 0; k < chunk; k += 64)
                    sum += (x[k] >> 7) & 255;
                int lo = sum / (chunk / 64) - 9;
                if (lo < 0)
                    lo = 0;
                *p++ = lo;
                Byte *sym = p, *exp = p + chunk;
                p += 3 * chunk / 2;
                for (int k = 0; k < chunk; k += 2) {
                    unsigned a = x[k], b0 = x[k + 1];
                    sym[k] = (a & 127) | ((a >> 8) & 128);
                    sym[k + 1] = (b0 & 127) | ((b0 >> 8) & 128);
                    unsigned u = (a >> 7) & 255, v = (b0 >> 7) & 255;
                    unsigned r = u - lo, s = v - lo;
                    if (r >= 15) {
                        *p++ = u;
                        r = 15;
                    }
                    if (s >= 15) {
                        *p++ = v;
                        s = 15;
                    }
                    exp[k / 2] = r | (s << 4);
                }
            }
            count[id] = p - data[id];
            check(count[id] <= n);
        });
        for (auto n : count)
            encodedBytes += n;
        check(!madvise(ptr, 2 * MAX * d, MADV_DONTNEED));
    }
    void pop(H *ptr) {
        int tiles = rows * (width / chunk);
        team([&](int id) {
            auto p = data[id];
            for (int j = tiles * id / NT; j < tiles * (id + 1) / NT; j++) {
                int lo = *p++;
                const Byte *sym = p, *exp = p + chunk;
                p += 3 * chunk / 2;
                auto x = ptr + j * chunk;
                for (int k = 0; k < chunk; k += 2) {
                    unsigned u = exp[k / 2] & 15, v = exp[k / 2] >> 4;
                    u = u == 15 ? *p++ : lo + u;
                    v = v == 15 ? *p++ : lo + v;
                    x[k] = (sym[k] & 127) | ((sym[k] & 128) << 8) | (u << 7);
                    x[k + 1] = (sym[k + 1] & 127) | ((sym[k + 1] & 128) << 8) | (v << 7);
                }
            }
            check(p == data[id] + count[id]);
            free(data[id]);
            data[id] = nullptr;
        });
        if (prefix)
            for (int j = bt->nt - 1; j >= 0; --j) {
                int r = ordinal[step][j];
                check(r <= j);
                if (r != j)
                    memcpy(ptr + j * width, ptr + r * width, 2 * width);
            }
    }
};
static Cut cx[L], cy[L], cg[L], cu[L];
