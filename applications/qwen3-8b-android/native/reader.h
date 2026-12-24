#pragma once
// Probe aligned I/O on the actual files. Encrypted storage may reject
// direct I/O even after a successful open.
static int inputFile(const char *path) {
    const int flags = O_RDONLY | O_NOFOLLOW;
    int fd = open(path, flags | O_DIRECT);
    if (fd >= 0) {
        alignas(4096) Byte page[4096];
        if (pread(fd, page, sizeof page, 0) == sizeof page) {
            printf("input %s direct\n", path);
            return fd;
        }
        close(fd);
    }
    printf("input %s buffered\n", path);
    return open(path, flags);
}
static I counterDelta(I after, I before) {
    return before >= 0 && after >= before ? after - before : -1;
}
