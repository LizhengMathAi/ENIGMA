#include "graph.h"
static int count = 0, position = 9, offset = 0;
static double rate(int s) {
    return s < 9 ? 1.e-4 * s / 9 : 1.e-4 * (1. + cos(3.141592653589793 * (s - 9) / 154.)) * 0.5;
}
static float optimizer() {
    double norm2 = 0;
    for (int i = 0; i < L; i++)
        for (int z = 0; z < 7; z++)
            for (int side = 0; side < 2; side++) {
                Factor &p = param[i][z];
                int idx = side ? p.b : p.a, n = 8 * (side ? dimOut[z] : dimIn[z]);
                double val = 0;
                for (int j = 0; j < n; j++)
                    val += double(grad[idx + j]) * grad[idx + j];
                float q = sqrt(val);
                norm2 += double(q) * q;
            }
    float total = sqrt(norm2);
    check(isfinite(total) && total > 0.f);
    float scale = fminf(1.f, 1.f / (total + 1e-6f));
    double lr = rate(position);
    count++;
    position++;
    float decay = 1. - lr * 0.1, alpha = lr / (1. - pow(0.9, count)),
          bias = sqrt(1. - pow(0.95, count));
    if (!step) {
        alpha1 = alpha;
        bias1 = bias;
    }
    par(NP / 128, [&](int t) {
        for (int n = t * 128; n < t * 128 + 128; n++) {
            float g = grad[n] * scale;
            float a = first[n] + .1f * (g - first[n]);
            float v = second[n] * .95f + .05f * g * g;
            first[n] = a;
            second[n] = v;
            theta[n] = theta[n] * decay - alpha * a / (sqrtf(v) / bias + 1.e-8f);
            grad[n] = step ? 0.f : g;
        }
    });
    offset = bt->end;
    return total;
}
static FILE *logfile;
static double start;
static void trace(int id, int p) {
    double now = clock_s() - start;
    fprintf(logfile, "%d,%d,%d,%.6f,%lld,%d,%lld\n", step, p, id, now, (long long)req, top,
            (long long)physical());
    fflush(logfile);
    if (id % 6 == 0 || id == 35)
        printf("step %d phase %d layer %d %.3fs\n", step, p, id, now);
}
static void run() {
    bt = batches + step;
    check(offset == bt->off[0]);
    req = 0;
    gateCount = keepPairs();
    masksSkipped = 0;
    memset(primalRows, 0, sizeof primalRows);
    memset(dualRows, 0, sizeof dualRows);
    memset(absentIn, -1, sizeof absentIn);
    memset(absentOut, -1, sizeof absentOut);
    memset(singleton, 0, sizeof singleton);
    for (int j = 0; j < 16; j++)
        singleton[bt->base[j]] = true;
    memset(visits, 0, sizeof visits);
    I rb = physical(), wb = physical(true);
    double lr = rate(position);
    denseTime = ioTime = decodeTime = 0;
    operations = savedRows = 0;
    start = clock_s();
    double utc = clock_s(CLOCK_REALTIME);
    mark(step * 10, 0);
    rawBytes = encodedBytes = 0;
    if (step)
        contractState();
    pairsSeen = 0;
    stripSeconds = 0;
    latentMasked = 0;
    resetSeal();
    resetPair();
    if (!step)
        tablesForGate();
    // No live gradients at the entry of either update.
    check(!madvise(grad, 4 * NP, MADV_DONTNEED));
    if (!step) {
        check(!madvise(first, 4 * NP, MADV_DONTNEED));
        check(!madvise(second, 4 * NP, MADV_DONTNEED));
        check(!posix_fadvise(efd, 0, 0, POSIX_FADV_RANDOM));
    }
    checkZero();
    check(zeroB == (step == 0));
    dictionary();
    if (step)
        check(!madvise(words, 2 * MAX * D, MADV_DONTNEED));
    cacheSplit = 19;
    reader.begin(false);
    for (int i = 0; i < L; i++) {
        mark(step * 10, i);
        top = 0;
        for (int z = 7; z < 11; z++)
            if (i || z != 7 || !step)
                bindOne(i, z, false);
        block(i, false);
        if (!i)
            check(!madvise(cuts[0], 2 * MAX * D, MADV_DONTNEED));
        if (i)
            cx[i].save(cuts[i], D, true);
        cy[i].save(savedY[i], D, i != L - 1);
        if (stash(i, 4)) {
            cg[i].save(savedG[i], F, i != L - 1);
            cu[i].save(savedU[i], F, i != L - 1);
        }
        trace(i, 0);
    }
    reader.end();
    for (auto b : reader.slot)
        check(!madvise(b, 12 << 20, MADV_DONTNEED));
    double forward = clock_s() - start;
    top = 0;
    mark(step * 10 + 1, L);
    objective();
    check(!madvise(cuts[L], 2 * MAX * D, MADV_DONTNEED));
    check(!madvise(temp, 1 << 24, MADV_DONTNEED));
    check(!madvise(w[5], 2 * D * F, MADV_DONTNEED));
    trace(L, 1);
    double loss = 0;
    for (double val : losses)
        loss += val;
    printf("weighted loss %.9f\n", loss);
    double middle = clock_s() - start;
    reader.begin(true);
    int issued = 0;
    for (int i = L - 1; i >= 0; i--) {
        mark(step * 10 + 2, i);
        top = 0;
        for (int z = 7; z < 11; z++)
            if (i || z != 7)
                bindOne(i, z, true);
        if (i)
            cx[i].pop(cuts[i]);
        cy[i].pop(savedY[i]);
        if (stash(i, 4)) {
            cg[i].pop(savedG[i]);
            cu[i].pop(savedU[i]);
        }
        block(i, true);
        if (step && i == 30)
            check(!madvise(acc + MP * D, 8 * MP * D, MADV_DONTNEED));
        // These cuts have no remaining consumer, even across updates.
        check(!madvise(cuts[i + 1], 2 * MAX * D, MADV_DONTNEED));
        check(!madvise(savedY[i], 2 * MAX * D, MADV_DONTNEED));
        if (stash(i, 4)) {
            check(!madvise(savedG[i], 2 * MAX * F, MADV_DONTNEED));
            check(!madvise(savedU[i], 2 * MAX * F, MADV_DONTNEED));
        }
        issued++;
        trace(i, 2);
    }
    if (!step) {
        check(!madvise(cuts[0], 2 * MAX * D, MADV_DONTNEED));
        check(!madvise(arena, 2 * capacity, MADV_DONTNEED));
        check(!madvise(w[5], 2 * D * F, MADV_DONTNEED));
        check(!madvise(w[0], 2 * D * F, MADV_DONTNEED));
    }
    reader.end();

    mark(step * 10 + 3, -1);
    double back = clock_s() - start;
    if (step)
        expandState();
    float norm = optimizer();
    if (!step) {
        // B_0=0 => dA_0 = m_A1 = v_A1 = 0, but decoupled decay of A is live.
        // Keep B's moments and the updated A. The state writer sees genuine zero pages.
        for (int i = 0; i < L; i++)
            for (int z = 0; z < 7; z++) {
                int a = param[i][z].a, n = dimIn[z] * 8;
                for (int k = 0; k < n; k++)
                    check(first[a + k] == 0 && second[a + k] == 0);
                check(!madvise(first + a, 4 * n, MADV_DONTNEED));
                check(!madvise(second + a, 4 * n, MADV_DONTNEED));
            }
    }
    if (!step) {
        check(!madvise(aBlock, 2 * MP * F, MADV_DONTNEED));
        check(!madvise(acc, 4 * MP * F, MADV_DONTNEED));
        check(!madvise(dX, 2 * MAX * D, MADV_DONTNEED));
    }
    double seconds = clock_s() - start;
    I phys = counterDelta(physical(), rb);
    mark(step * 10 + 4, -1);
    fprintf(stdout, "step %d seconds %.4f norm %.9g loss %.9f GiB %.6f physical %.6f\n", step,
            seconds, norm, loss, req / 1073741824., phys / 1073741824.);
    char name[48];
    snprintf(name, sizeof name, "step%d.json", step);
    FILE *fp = fopen(name, "w");
    check(fp);
    fprintf(fp,
            "{\"step\":%d,\"route\":%d,\"tokens\":%d,\"supervised\":%d,\"embed_rows\":%d,"
            "\"issued\":%d,\"seconds\":%.9f,\"start\":%.9f,\"utc\":%.6f,\"forward\":%.9f,"
            "\"objective\":%.9f,\"reverse\":%.9f,\"optimizer\":%.9f,\"norm\":%.12g,\"lr\":%.17g,"
            "\"next_lr\":%.17g,\"count\":%d,\"position\":%d,\"seed\":142,\"philox\":%d,\"direct\":%"
            "lld,\"physical\":%lld,\"losses\":[",
            step, route, inputRows[step], bt->ns, embeds, issued, seconds, start, utc, forward,
            middle - forward, back - middle, seconds - back, norm, lr, rate(position), count,
            position, offset, (long long)req, (long long)phys);
    for (int j = 0; j < 16; j++)
        fprintf(fp, "%s%.17g", j ? "," : "", losses[j]);
    fprintf(fp, "],\"visits\":[");
    for (int i = 0; i < 398; i++)
        fprintf(fp, "%s%d", i ? "," : "", visits[i]);
    fprintf(fp,
            "],\"mm\":%.9f,\"pread\":%.9f,\"decode\":%.9f,\"dense_macs\":%lld,"
            "\"active\":%d,\"prefixes\":%d,\"saved_rows\":%lld,\"new_tokens\":%d,"
            "\"union_tokens\":%d,\"zero_B\":%d,\"gate_count\":%d,\"turn\":%d",
            denseTime, ioTime, decodeTime, (long long)operations, bt->nt, uniqueRows[step],
            (long long)savedRows, activeRows, dictSize, int(zeroB), gateCount, cacheSplit);
    fprintf(fp, ",\"removed_dual_rows\":%d,\"carry\":%d", masksSkipped, int(carryDown()));
    fprintf(
        fp,
        ",\"tape_bytes\":0,\"tape_cuts\":0,\"raw_cut\":%lld,\"pack_cut\":%lld,\"write_bytes\":%lld",
        (long long)rawBytes, (long long)encodedBytes,
        (long long)(counterDelta(physical(true), wb)));
    fprintf(fp, ",\"schedule\":[%d,%d,%d,%d]", plans[0], plans[1], plans[2], plans[3]);
    fprintf(fp, ",\"reader_busy\":%.9f", reader.busy);
    fprintf(fp, ",\"strips\":%d,\"strip_seconds\":%.9f,\"masked6\":%lld", pairsSeen, stripSeconds,
            (long long)latentMasked);
    logSeal(fp);
    logPair(fp);
    const char *names[] = {"primal_rows", "dual_rows", "zero_input", "zero_cotangent"};
    int(*lists[])[7] = {primalRows, dualRows, absentIn, absentOut};
    for (int k = 0; k < 4; k++) {
        fprintf(fp, ",\"%s\":[", names[k]);
        for (int i = 0; i < L; i++)
            for (int z = 0; z < 7; z++)
                fprintf(fp, "%s%d", i || z ? "," : "", lists[k][i][z]);
        fputs("]", fp);
    }
    fputs("}\n", fp);
    check(!fclose(fp));
    snprintf(name, sizeof name, "state%d.bin", step);
    fp = fopen(name, "wb");
    check(fp);
    wr(fp, theta, 4 * NP);
    wr(fp, first, 4 * NP);
    wr(fp, second, 4 * NP);
    wr(fp, invfreq, 256);
    wr(fp, &count, 4);
    wr(fp, &position, 4);
    wr(fp, &offset, 4);
    check(!fclose(fp));
}
int main(int argc, char **argv) {
    check(argc == 2 && getpagesize() == 4096);
    setvbuf(stdout, nullptr, _IOLBF, 0);
    guarded = !strcmp(argv[1], "trim");
    check(guarded);
    route = 15;
    variant = 6;
    check(NP % 128 == 0);
    pthread_t sampler;
    check(!pthread_create(&sampler, nullptr, watch, nullptr));
    startPool();

    initFiles();
    initParams();
    workspace();
    logfile = fopen("trace.csv", "w");
    check(logfile);
    fprintf(logfile, "step,phase,layer,elapsed,requested,live_words,read_bytes\n");
    for (step = 0; step < 2; step++)
        run();
    fclose(logfile);

    shutdownPool();
    __atomic_store_n(&done, 1, __ATOMIC_RELAXED);
    pthread_join(sampler, nullptr);
    printf("finished %s\n", argv[1]);
}
