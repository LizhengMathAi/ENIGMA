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
    par(NP / 128, [&](int t) {
        for (int n = t * 128; n < t * 128 + 128; n++) {
            float g = grad[n] * scale;
            float a = first[n] + .1f * (g - first[n]);
            float v = second[n] * .95f + .05f * g * g;
            first[n] = a;
            second[n] = v;
            theta[n] = theta[n] * decay - alpha * a / (sqrtf(v) / bias + 1.e-8f);
            grad[n] = 0;
        }
    });
    offset = bt->end;
    return total;
}
static FILE *logfile;
static double start;
static void trace(int id, int p) {
    double now = clock_s() - start;
    fprintf(logfile, "%d,%d,%d,%.6f,%lld,%d\n", step, p, id, now, (long long)req, top);
    fflush(logfile);
    if (id % 6 == 0 || id == 35)
        printf("step %d phase %d layer %d %.3fs\n", step, p, id, now);
}
static void run() {
    bt = batches + step;
    check(offset == bt->off[0]);
    req = 0;
    memset(visits, 0, sizeof visits);
    I rb = physical();
    double lr = rate(position);
    start = clock_s();
    double utc = clock_s(CLOCK_REALTIME);
    mark(step * 10, 0);
    embed(cuts[0]);
    for (int i = 0; i < L; i++) {
        mark(step * 10, i);
        top = 0;
        for (int z = 0; z < 11; z++)
            bindOne(i, z, false);
        block(i, false, nullptr);
        trace(i, 0);
    }
    double forward = clock_s() - start;
    top = 0;
    mark(step * 10 + 1, L);
    objective();
    trace(L, 1);
    double loss = 0;
    for (double val : losses)
        loss += val;
    printf("weighted loss %.9f\n", loss);
    double middle = clock_s() - start;
    int issued = 0;
    for (int i = L - 1; i >= 0; i--) {
        mark(step * 10 + 2, i);
        top = 0;
        bool front = route < 2 && early[route][step][i];
        H *ready = nullptr;
        if (front) {
            bindOne(i, 6, true);
            ready = image(i);
            issued++;
        }
        for (int z = 0; z < 11; z++)
            if (!front || z != 6)
                bindOne(i, z, true);
        if (route < 2 && !front)
            ready = image(i);
        block(i, true, ready);
        trace(i, 2);
    }
    mark(step * 10 + 3, -1);
    double back = clock_s() - start;
    float norm = optimizer();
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
            step, route, bt->nt, bt->ns, embeds, issued, seconds, start, utc, forward,
            middle - forward, back - middle, seconds - back, norm, lr, rate(position), count,
            position, offset, (long long)req, (long long)phys);
    for (int j = 0; j < 16; j++)
        fprintf(fp, "%s%.17g", j ? "," : "", losses[j]);
    fprintf(fp, "],\"visits\":[");
    for (int i = 0; i < 398; i++)
        fprintf(fp, "%s%d", i ? "," : "", visits[i]);
    fputs("]}\n", fp);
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
    route = !strcmp(argv[1], "leanbase") ? 0
            : !strcmp(argv[1], "fit")    ? 1
            : !strcmp(argv[1], "plain")  ? 2
                                         : -1;
    check(route >= 0);
    check(NP % 128 == 0);
    pthread_t sampler;
    check(!pthread_create(&sampler, nullptr, watch, nullptr));
    startPool();
    initFiles();
    initParams();
    workspace();
    logfile = fopen("trace.csv", "w");
    check(logfile);
    fprintf(logfile, "step,phase,layer,elapsed,requested,live_words\n");
    for (step = 0; step < 2; step++)
        run();
    fclose(logfile);
    shutdownPool();
    __atomic_store_n(&done, 1, __ATOMIC_RELAXED);
    pthread_join(sampler, nullptr);
    printf("finished %s\n", argv[1]);
}
