#pragma once
#include <semaphore.h>
// The program order used to consume ranges depends on where the cuts reside.
// A single reader owns exactly the ranges of one sweep. No reads escape a step.
struct Reader {
    static constexpr int ring = 2;
    Range list[4096];
    int count, used;
    bool active, reverse;
    Byte *slot[ring];
    sem_t avail, ready;
    pthread_t worker;
    double busy;
    void add(int i, int z) {
        check(i || z >= 3 || (online && !reverse && !step));
        const Table &t = tables[11 * i + z];
        for (int j = 0; j < t.count; j++) {
            check(count < 4096 && t.parts[j].bytes <= 12 << 20);
            list[count++] = t.parts[j];
        }
    }
    static void wait(sem_t *s) {
        int r;
        do {
            r = sem_wait(s);
        } while (r && errno == EINTR);
        check(!r);
    }
    static void *fill(void *p) {
        Reader &q = *(Reader *)p;
        for (int j = 0; j < q.count; j++) {
            wait(&q.avail);
            const Range &r = q.list[j];
            double t = clock_s();
            check(pread(wfd, q.slot[j % ring], r.bytes, I(r.page) * 4096) == r.bytes);
            q.busy += clock_s() - t;
            check(!sem_post(&q.ready));
        }
        return nullptr;
    }
    void begin(bool rev) {
        check(!active);
        reverse = rev;
        count = used = 0;
        if (!rev)
            busy = 0;
        for (auto &b : slot)
            if (!b)
                b = mem<Byte>(12 << 20);
        for (int a = 0; a < L; a++) {
            int i = rev ? L - 1 - a : a;
            for (int z = 7; z < 11; z++)
                if (i || z != 7 || (!step && !rev))
                    add(i, z);
            if (!rev) {
                for (int z = 0; z < 7; z++)
                    if (i || z >= 3 || (online && !step))
                        add(i, z);
            } else {
                if (i != L - 1 || !carryDown())
                    add(i, 6);
                bool saved = storedGU(i);
                if (strip(i)) {
                    for (int h = 0; h < 6; h++)
                        for (int z = 4; z < 6; z++) {
                            auto &t = tables[11 * i + z];
                            check(count < 4096 && t.count == 6 && t.parts[h].bytes <= 12 << 20);
                            list[count++] = t.parts[h];
                        }
                } else {
                    add(i, saved ? 5 : 4);
                    add(i, saved ? 4 : 5);
                }
                if (storedTrio())
                    add(i, 3);
                if (i)
                    for (int j = 0; j < 3; j++)
                        add(i, storedTrio() ? 2 - j : j);
                if (!storedTrio())
                    add(i, 3);
            }
        }
        active = true;
        check(!sem_init(&avail, 0, ring));
        check(!sem_init(&ready, 0, 0));
        check(!pthread_create(&worker, nullptr, fill, this));
    }
    Byte *take(const Range &r) {
        double t = clock_s();
        check(used < count && !memcmp(&list[used], &r, sizeof r));
        wait(&ready);
        ioTime += clock_s() - t;
        req += r.bytes;
        return slot[used++ % ring];
    }
    void release() { check(!sem_post(&avail)); }
    void end() {
        check(active && used == count);
        check(!pthread_join(worker, nullptr));
        check(!sem_destroy(&ready) && !sem_destroy(&avail));
        active = false;
    }
};
static Reader reader;
