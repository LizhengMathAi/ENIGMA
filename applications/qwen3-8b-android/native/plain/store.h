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
static Table tables[398];
static int early[2][2][L];
static int shift, wfd, efd, route, step;
static I req;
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
    }
    check(fgetc(fp) == EOF);
    fclose(fp);
    wfd = inputFile("weights.bin");
    efd = inputFile("embed.bin");
    check(wfd >= 0 && efd >= 0);
    temp = mem<Byte>(1 << 24);
    for (int p = 0; p < 11; p++)
        w[p] = mem<H>(elems[p]);
    finalNorm = mem<H>(D);
}
static void direct(int fd, Byte *buf, int n, I off) {
    check((n & 4095) == 0 && pread(fd, buf, n, off) == n);
    req += n;
}
static int embedsSeen[V];
static void embed(H *x) {
    memset(embedsSeen, 0, sizeof embedsSeen);
    embeds = 0;
    for (int t = 0; t < bt->nt; t++) {
        int id = bt->idx[t], prev = embedsSeen[id];
        if (!prev) {
            direct(efd, temp, 12288, I(id) * 8192);
            memcpy(x + t * D, temp + shift, 2 * D);
            embedsSeen[id] = t + 1;
            embeds++;
        } else
            memcpy(x + t * D, x + (prev - 1) * D, 2 * D);
    }
}
// 0 = fresh compressed file read, 1 = permanent, 2 = reverse to next step,
// 3 = forward to this step's reverse. Plain has no such edges.
static void bind(int id, H *out, int n, bool rev) {
    Table &t = tables[id];
    int mode = route < 2 ? t.code[route][step] : 0;
    bool newhold = (mode == 1 && !t.held) || (mode == 2 && rev) || (mode == 3 && !rev);
    bool release = (mode == 2 && !rev && step) || (mode == 3 && rev);
    int bytes = 0;
    for (int j = 0; j < t.count; j++)
        bytes += t.parts[j].bytes;
    bool hit = t.held != nullptr;
    if (newhold) {
        check(!hit);
        t.held = mem<Byte>(bytes);
    }
    if (!hit)
        visits[id]++;
    int pos = 0, m = 0;
    for (int j = 0; j < t.count; j++) {
        Range r = t.parts[j];
        check(r.bytes > 0 && r.bytes <= (1 << 24) && r.len + m <= n);
        Byte *dst = t.held ? t.held + pos : temp;
        if (!hit)
            direct(wfd, dst, r.bytes, I(r.page) * 4096);
        if (r.used < 0)
            memcpy(out + m, dst, r.len * 2);
        else
            decode(dst, out + m, r.len);
        m += r.len;
        pos += r.bytes;
    }
    check(m == n);
    if (release) {
        check(hit);
        free(t.held);
        t.held = nullptr;
    }
}
static void bindOne(int i, int p, bool rev) {
    if (route < 2 && i == 0 && p >= 3 && p < 7 && !rev && step == 1)
        return;
    if (route < 2 && i == 0 && p < 3 && rev)
        return;
    bind(11 * i + p, w[p], elems[p], rev);
}
static I physical() {
    FILE *fp = fopen("/proc/self/io", "r");
    if (!fp)
        return -1;
    char line[128];
    long long r = -1;
    while (fgets(line, sizeof line, fp))
        if (sscanf(line, "read_bytes: %lld", &r) == 1)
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
