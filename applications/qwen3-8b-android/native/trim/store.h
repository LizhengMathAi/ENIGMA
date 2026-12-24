#pragma once
#include "random.h"
#include <fcntl.h>
#include "../reader.h"
#include <sys/mman.h>
#include <sys/stat.h>
constexpr int D = 4096, F = 12288, V = 151936, L = 36, NP = 21823488, MAX = 1152;
constexpr int dimIn[] = {D, D, D, D, D, D, F};
constexpr int dimOut[] = {D, 1024, 1024, D, F, F, D};
constexpr int elems[] = {D * D, D * 1024, D * 1024, D *D, D *F, D *F, D *F, D, D, 128, 128};
struct Range {
    int page, bytes, len, used;
};
struct Table {
    int count;
    Range parts[100];
    Byte *held;
    int code[2][2];
};
struct Batch {
    int n[16], off[16], span[16], idx[MAX], label[MAX], base[17], sup[16], nt, ns, end;
};
static Batch batches[2], *bt;
static int inputRows[2], ordinal[2][MAX], uniqueRows[2], rep[2][MAX];
static int cacheSplit = 18;

static int activeRows;
static I savedRows, operations;
static double ioTime, decodeTime;
static void compact(Batch &v, int s) {
    Batch old = v;
    inputRows[s] = v.nt;
    int m = 0;
    for (int j = 0; j < 16; j++) {
        int st = old.base[j];
        v.base[j] = m;
        --v.n[j]; // last input has neither a target nor a future consumer
        bool common[16];
        memset(common, 1, sizeof common);
        for (int a = 0; a < v.n[j]; a++, m++) {
            v.idx[m] = old.idx[st + a];
            v.label[m] = old.label[st + a + 1];
            int source = -1;
            for (int h = 0; h < j; h++) {
                common[h] = common[h] && a < v.n[h] && v.idx[m] == v.idx[v.base[h] + a];
                if (s == 0 && common[h])
                    source = ordinal[s][v.base[h] + a];
            }
            if (source < 0) {
                source = uniqueRows[s]++;
                rep[s][source] = m;
            }
            ordinal[s][m] = source;
        }
    }
    v.base[16] = v.nt = m;
    check(m == inputRows[s] - 16);
}

static Table tables[398];
static int early[2][2][L];
static int shift, wfd, efd, route, step;
static I req;
// Immutable support of each contraction; a dead query is not a dead key/value.
static bool singleton[MAX];
static bool live(int i, int z, int t) {
    if (z == 1 || z == 2)
        return true;
    if (z == 0 && singleton[t])
        return false;
    return i != L - 1 || bt->label[t] != -100;
}
static bool partial(int i, int z) { return z == 0 || (i == L - 1 && z >= 3); }
static bool carryDown() { return !step || route == 11; }
static int absentIn[L][7], absentOut[L][7];
// At least one nonzero multiplier witnesses each input coefficient direction.
// A live direction may be sparse. Only a wholly zero direction can be removed this way.
static int emptyColumns(const H *x, int rows, int cols) {
    int empty = 0;
    for (int k = 0; k < cols; k++) {
        int t = 0;
        while (t < rows && !(x[t * cols + k] & 0x7fff))
            ++t;
        empty += t == rows;
    }
    return empty;
}
static int primalRows[L][7], dualRows[L][7], masksSkipped;
static constexpr bool online = true;
static int target[2] = {11, 2};
static bool guarded;
static bool strip(int i) { return step && i >= 30 && i < L - 2; }
static int keepPairs() { return target[step]; }
static bool stash(int i, int z) { return (z == 4 || z == 5) && i >= L - keepPairs(); }
static bool storedGU(int i) { return stash(i, 4); }
static bool storedTrio() { return false; }
static int visits[398], embeds;
static Byte *temp;
static H *w[11], *finalNorm;
static void rd(FILE *fp, void *p, size_t n) { check(fread(p, 1, n, fp) == n); }
static void wr(FILE *fp, const void *p, size_t n) { check(fwrite(p, 1, n, fp) == n); }
static void initFiles() {
    FILE *fp = fopen("plan.bin", "rb");
    check(fp);
    int tag;
    rd(fp, &tag, 4);
    check(tag == 0x351033);
    rd(fp, &shift, 4);
    check(shift > 0 && shift < 4096);
    for (auto &x : tables) {
        rd(fp, &x.count, 4);
        check(x.count > 0 && x.count <= 100);
        rd(fp, x.parts, 16 * x.count);
    }
    for (int k = 0; k < 2; k++)
        for (int s = 0; s < 2; s++) {
            for (auto &x : tables)
                rd(fp, &x.code[k][s], 4);
            rd(fp, early[k][s], 4 * L);
        }
    int cursor = 0;
    for (auto &z : batches) {
        for (int j = 0; j < 16; j++) {
            rd(fp, z.n + j, 4);
            rd(fp, z.off + j, 4);
            rd(fp, z.span + j, 4);
            int n = z.n[j], p = z.base[j];
            check(n > 1 && n <= 128 && n + p <= MAX && z.off[j] == cursor);
            rd(fp, z.idx + p, 4 * n);
            rd(fp, z.label + p, 4 * n);
            check(z.label[p] == -100 && z.label[p + n - 1] >= 0);
            for (int t = 0; t < n; t++) {
                check(z.idx[p + t] >= 0 && z.idx[p + t] < V);
                if (z.label[p + t] != -100) {
                    check(z.label[p + t] >= 0 && z.label[p + t] < V);
                    z.ns++;
                    z.sup[j]++;
                }
            }
            z.base[j + 1] = p + n;
            check(z.span[j] == 6 * stride(n * D) + stride(n * F));
            cursor += L * z.span[j];
        }
        z.end = cursor;
        z.nt = z.base[16];
        compact(z, int(&z - batches));
    }
    check(fgetc(fp) == EOF);
    fclose(fp);
    wfd = inputFile("weights.bin");
    efd = inputFile("embed.bin");
    check(wfd >= 0 && efd >= 0);
    temp = mem<Byte>(1 << 24);
    // The attention family, first down contraction and expanded pair have disjoint lifetimes.
    H *window = mem<H>(D * F);
    for (int p = 0; p < 11; ++p)
        w[p] = p < 7 ? window : mem<H>(elems[p]);
    w[1] = window + D * D;
    w[2] = w[1] + D * 1024;
    w[3] = w[2] + D * 1024;
    w[5] = mem<H>(D * F);
    finalNorm = mem<H>(D);
}
static void direct(int fd, Byte *buf, int n, I off) {
    double t = clock_s();
    check((n & 4095) == 0 && pread(fd, buf, n, off) == n);
    req += n;
    ioTime += clock_s() - t;
}
// A decoded window can die as soon as the next dependency is a cut.
static bool pulling;
static H *coeff(int i, int z) {
    if (z == 5 && (!pulling || stash(i, z)))
        return w[0];
    return w[z];
}
#include "queue.h"
// The system can discard hinted pages. Only successful pread increments requested bytes.
// Keep the suffix at the forward/reverse turn and a prefix across update boundaries.
static void loadRange(const Range &r, H *dst, bool drop) {
    I pos = I(r.page) * 4096;
    check(r.bytes > 0 && r.bytes <= 1 << 24);
    Byte *source = temp;
    if (reader.active)
        source = reader.take(r);
    else
        direct(wfd, temp, r.bytes, pos);
    if (drop)
        check(posix_fadvise(wfd, pos, r.bytes, POSIX_FADV_DONTNEED) == 0);
    double clock = clock_s();
    if (r.used < 0)
        memcpy(dst, source, 2 * r.len);
    else
        decode(source, dst, r.len);
    if (reader.active)
        reader.release();
    decodeTime += clock_s() - clock;
}

static void bind(int id, H *out, int n, bool rev) {

    Table &t = tables[id];
    visits[id]++;
    bool drop = rev ? (id / 11 >= 22 || step == 1) : (id / 11 < cacheSplit);
    int m = 0;
    for (int j = 0; j < t.count; j++) {
        Range r = t.parts[j];
        check(r.len + m <= n);
        loadRange(r, out + m, drop);
        m += r.len;
    }
    check(m == n);
}

static void bindOne(int i, int p, bool rev) {
    check(i || p >= 3 || (online && !rev && !step));
    pulling = rev;
    bind(11 * i + p, coeff(i, p), elems[p], rev);
}
static I physical(bool written = false) {
    FILE *fp = fopen("/proc/self/io", "r");
    if (!fp)
        return -1;
    char line[128];
    long long r = -1;
    while (fgets(line, sizeof line, fp))
        if (sscanf(line, written ? "write_bytes: %lld" : "read_bytes: %lld", &r) == 1)
            break;
    fclose(fp);

    return r;
}
static volatile int phase = -1, layer = -1, done = 0;
static void sample(FILE *fp) {
    long pss = 0, rss = 0, swap = 0, avail = 0, hwm = 0, freeSw = 0;
    char line[256];
    const char *sources[] = {"/proc/self/smaps_rollup", "/proc/meminfo", "/proc/self/status"};
    for (auto name : sources) {
        FILE *fd = fopen(name, "r");
        if (!fd)
            continue;
        while (fgets(line, sizeof(line), fd)) {
            sscanf(line, "Pss: %ld", &pss);
            sscanf(line, "Rss: %ld", &rss);
            sscanf(line, "Swap: %ld", &swap);
            sscanf(line, "MemAvailable: %ld", &avail);
            sscanf(line, "VmHWM: %ld", &hwm);
            sscanf(line, "SwapFree: %ld", &freeSw);
        }
        fclose(fd);
    }

    fprintf(fp, "%.6f,%d,%d,%ld,%ld,%ld,%ld,%ld,%ld\n", clock_s(),
            __atomic_load_n(&phase, __ATOMIC_RELAXED), __atomic_load_n(&layer, __ATOMIC_RELAXED),
            pss, rss, swap, hwm, avail, freeSw);
    fflush(fp);
}
static void *watch(void *) {
    FILE *fp = fopen("usage.csv", "w");
    check(fp);
    fprintf(fp,
            "seconds,phase,layer,pss_kib,rss_kib,swap_kib,hwm_kib,available_kib,swapfree_kib\n");
    do {
        sample(fp);
        usleep(80000);
    } while (!__atomic_load_n(&done, __ATOMIC_RELAXED));
    sample(fp);
    fclose(fp);
    return nullptr;
}
static void mark(int p, int i) {
    __atomic_store_n(&phase, p, __ATOMIC_RELAXED);
    __atomic_store_n(&layer, i, __ATOMIC_RELAXED);
}
