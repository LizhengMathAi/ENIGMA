#pragma once
// A proof concerns the final BF16 consumer of an ordered FP32 prefix, not
// equality over the reals. Defer uncertain rows to ordinary DPBF16 rectangles.
static I sealPass, sealTotal, sealPad;
static double sealSecs;
static void resetSeal() {
    sealPass = sealTotal = sealPad = 0;
    sealSecs = 0;
}
static void logSeal(FILE *fp) {
    fprintf(fp, ",\"sealed\":%lld,\"tried\":%lld,\"extra_rows\":%lld,\"seal_s\":%.9f",
            (long long)sealPass, (long long)sealTotal, (long long)sealPad, sealSecs);
}
constexpr int tailK = 384;
static void finishTail(const H *e, const H *weight, H *back, int n) {
    constexpr int K = tailK;
    int rows = (n + R - 1) / R * R;
    double t0 = clock_s();
    double mass[MAX], largest[MAX];
    for (int t = 0; t < n; t++) {
        double a = 0, h = 0;
        for (int k = 0; k < K; k++) {
            double u = fabs(f(e[t * K + k]));
            check(u <= 256);
            a += u;
            h = fmax(h, u);
        }
        mass[t] = a;
        largest[t] = h;
    }
    I passed[NT] = {}, extra[NT] = {};
    team([&](int tid) {
        H *a = aBlock + tid * MP * K;
        float *carry = acc + MP * D + tid * MP * C;
        int index[MP];
        for (int c = tid * C; c < D; c += NT * C) {
            H hi[C] = {};
            for (int j = 0; j < K; j++)
                for (int k = 0; k < C; k++) {
                    H v = weight[j * D + c + k] & 32767;
                    hi[k] = v > hi[k] ? v : hi[k];
                }
            for (auto v : hi)
                check(f(v) <= 256);
            int nf = 0;
            for (int t = 0; t < n; t++) {
                float *s = acc + c * rows + t * C;
                bool safe = true;
                for (int k = 0; k < C; k++) {
                    const double x = s[k], ax = fabs(x), w = f(hi[k]);
                    if (!(ax >= 0x1p-90 && ax <= 0x1p80)) {
                        safe = false;
                        break;
                    }
                    // Even just below a power of two, a product smaller than this
                    // cannot move x by a single FP32 rounding.
                    if (largest[t] * w < ax * 0x1p-26)
                        continue;
                    constexpr double ku = K * 0x1p-24;
                    double bound = (1.000001 * mass[t] * w + ku * ax + K * 0x1p-110) / (1 - ku);
                    if (b(float(x - bound)) != b(float(x + bound))) {
                        safe = false;
                        break;
                    }
                }
                if (!safe) {
                    index[nf++] = t;
                    continue;
                }
                for (int k = 0; k < C; k++)
                    back[t * D + c + k] = b(s[k]);
            }
            passed[tid] += n - nf;
            if (!nf)
                continue;
            int size = (nf + R - 1) / R * R;
            extra[tid] += size - nf;
            for (int r = 0; r < size; r++) {
                int t = index[small(r, nf - 1)];
                memcpy(carry + r * C, acc + c * rows + t * C, C * 4);
                for (int j = 0; j < K / 2; j++)
                    memcpy(a + (r / R) * K * R + 2 * (j * R + r % R), e + t * K + j * 2, 4);
            }
            packed(weight, bBlock[tid], K, D, 0, K, c, false);
            micro(size, K, a, bBlock[tid], carry, false);
            for (int r = 0; r < nf; r++)
                for (int k = 0; k < C; k++)
                    back[index[r] * D + c + k] = b(carry[r * C + k]);
        }
    });
    I success = 0;
    for (int i = 0; i < NT; i++) {
        success += passed[i];
        sealPad += extra[i];
    }
    sealPass += success;
    sealTotal += I(n) * D / C;
    operations += (I(n) * D - success * C) * K;
    sealSecs += clock_s() - t0;
}
