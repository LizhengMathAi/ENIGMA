#pragma once
// Each pair is one node of the specified rank-eight reduction tree. A dictionary
// key is the full ordered pair of BF16 bit strings for the current optimizer version.
struct Pairs {
    static constexpr int cap = 32768;
    alignas(64) int keys[4][F];
    alignas(64) float x[4][F], y[4][F];
    int count[4], width;
    void make(const V8 *v, int lo, int n) {
        width = n;
        check(n <= F && !(n % 16));
        for (int a = 0; a < 4; a++) {
            int first[cap] = {};
            U words[F];
            int size = 0;
            for (int j = 0; j < n; j++) {
                float u = v[lo + j][a * 2], w = v[lo + j][a * 2 + 1];
                U val = U(b(u)) | (U(b(w)) << 16);
                U p = ((val ^ (val >> 13)) * 2654435761u) >> 17;
                while (first[p] && words[first[p] - 1] != val)
                    p = (p + 1) & (cap - 1);
                if (!first[p]) {
                    x[a][size] = u;
                    y[a][size] = w;
                    words[size] = val;
                    first[p] = ++size;
                }
                keys[a][j] = first[p] - 1;
            }
            count[a] = size;
        }
    }
    void apply(H *out, V8 h) const {
        alignas(64) float sub[4][F];
        for (int a = 0; a < 4; a++)
            for (int j = 0; j < count[a]; j++)
                sub[a][j] = x[a][j] * h[2 * a] + y[a][j] * h[2 * a + 1];
#ifdef __x86_64__
        for (int j = 0; j < width; j += 16) {
            __m512 l[4];
#pragma unroll
            for (int a = 0; a < 4; a++)
                l[a] = _mm512_i32gather_ps(_mm512_load_si512(keys[a] + j), sub[a], 4);
            __m512 sum = (l[0] + l[1]) + (l[2] + l[3]);
            auto roundBits = [](__m512 a) {
                __m512i v = _mm512_castps_si512(a);
                return _mm512_srli_epi32(
                    _mm512_add_epi32(_mm512_add_epi32(v, _mm512_set1_epi32(32767)),
                                     _mm512_srli_epi32(v, 16) & _mm512_set1_epi32(1)),
                    16);
            };
            auto widen = [](__m512i a) { return _mm512_castsi512_ps(_mm512_slli_epi32(a, 16)); };
            __m512 prev =
                widen(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(out + j))));
            __m512 next = prev + _mm512_set1_ps(4.f) * widen(roundBits(sum));
            _mm256_storeu_si256((__m256i *)(out + j), _mm512_cvtepi32_epi16(roundBits(next)));
        }
#else
        for (int j = 0; j < width; j++) {
            float v = (sub[0][keys[0][j]] + sub[1][keys[1][j]]) +
                      (sub[2][keys[2][j]] + sub[3][keys[3][j]]);
            out[j] = b(f(out[j]) + 4.f * f(b(v)));
        }
#endif
    }
};
static Pairs paired;
static I pairRaw[2], pairUsed[2];
static int mapsBuilt;
static void makePairs(int i, int z, bool replay, int lo, int n) {
    paired.make(param[i][z].vb, lo, n);
    int active = 0;
    for (int t = 0; t < bt->nt; t++)
        active += live(i, z, t);
    mapsBuilt++;
    for (auto v : paired.count) {
        pairRaw[replay] += I(2) * active * n;
        pairUsed[replay] += I(2) * active * v;
    }
}
static void resetPair() { pairRaw[0] = pairRaw[1] = pairUsed[0] = pairUsed[1] = mapsBuilt = 0; }
static void logPair(FILE *fp) {
    fprintf(fp, ",\"maps\":%d,\"pair_raw\":[%lld,%lld],\"pair_used\":[%lld,%lld]", mapsBuilt,
            (long long)pairRaw[0], (long long)pairRaw[1], (long long)pairUsed[0],
            (long long)pairUsed[1]);
}
