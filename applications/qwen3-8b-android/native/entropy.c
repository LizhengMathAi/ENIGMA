#include <stdint.h>
#include <stdlib.h>
#include <assert.h>
#include <math.h>
#include <string.h>
#define L 65536u
#define LANES 32
#define GROUP 16384
#define BITS 11
#define TOT (1u << BITS)
// P(exponent | most significant mantissa bit), separate raw sign + seven bits.
// A 16-bit radix allows all frequency-1 events to normalize in a single shift.
int encode(const uint16_t *x, uint8_t *out, int n) {
    assert(n % GROUP == 0);
    unsigned count[512] = {0}, freq[512] = {0}, start[512] = {0};
    for (int i = 0; i < n; i++) {
        unsigned a = x[i];
        count[(a >> 6) & 511]++;
        out[i] = (a & 127) | ((a >> 8) & 128);
    }
    unsigned *table = (unsigned *)(out + n);
    for (unsigned c = 0; c < 2; c++) {
        unsigned used = 0;
        double gain[512] = {0};
        for (int i = c; i < 512; i += 2)
            if (count[i]) {
                used++;
                freq[i] = 1;
                gain[i] = count[i] * log(2.0);
            }
        if (!used) {
            memset(table + c * TOT, 0, TOT * 4);
            continue;
        }
        while (used++ < TOT) {
            int j = c;
            for (int i = c + 2; i < 512; i += 2)
                if (gain[i] > gain[j])
                    j = i;
            freq[j]++;
            gain[j] = count[j] * log1p(1.0 / freq[j]);
        }
        unsigned off = 0;
        for (unsigned i = c; i < 512; i += 2) {
            start[i] = off;
            for (unsigned k = 0; k < freq[i]; k++)
                table[c * TOT + off++] = (i >> 1) | (freq[i] << 8) | (k << 20);
        }
        assert(off == TOT);
    }
    unsigned groups = n / GROUP;
    uint32_t *offsets = table + 2 * TOT;
    uint32_t *seeds = offsets + groups;
    unsigned pos = (uint16_t *)(seeds + groups * LANES) - (uint16_t *)out;
    uint16_t *temp = malloc(2 * n);
    assert(temp);
#pragma omp parallel for schedule(static) num_threads(4)
    for (int g = 0; g < (int)groups; g++) {
        unsigned state[LANES];
        for (int j = 0; j < LANES; j++)
            state[j] = L;
        uint16_t *base = temp + g * GROUP;
        int cursor = GROUP;
        for (int i = GROUP - 1; i >= 0; i--) {
            unsigned e = (x[g * GROUP + i] >> 6) & 511;
            unsigned f = freq[e], a = state[i % LANES];
            if ((a >> (32 - BITS)) >= f) {
                base[--cursor] = (uint16_t)a;
                a >>= 16;
            }
            state[i % LANES] = (a / f) * TOT + (a % f) + start[e];
        }
        memcpy(seeds + g * LANES, state, sizeof(state));
        offsets[g] = cursor;
    }
    for (unsigned g = 0; g < groups; g++) {
        int cursor = offsets[g];
        offsets[g] = pos;
        memcpy((uint16_t *)out + pos, temp + g * GROUP + cursor, 2 * (GROUP - cursor));
        pos += GROUP - cursor;
    }
    free(temp);
    return pos * 2;
}
