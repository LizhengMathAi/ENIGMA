// Evict just these three read-only files before a fresh process. Measure, do not
// assume, how many pages remain. No privileges, global settings, or host flush.
#include <fcntl.h>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <stdlib.h>
#include <unistd.h>

static size_t resident(void *map, size_t bytes) {
    size_t pages = bytes / 4096;
    auto flags = static_cast<unsigned char *>(malloc(pages));
    if (!flags || mincore(map, bytes, flags))
        abort();
    size_t count = 0;
    for (size_t i = 0; i < pages; ++i)
        count += flags[i] & 1;
    free(flags);
    return count;
}
int main() {
    if (getpagesize() != 4096)
        return 1;
    const char *names[] = {"weights.bin", "embed.bin", "lex.bin"};
    for (const char *name : names) {
        int fd = open(name, O_RDONLY);
        struct stat st;
        if (fd < 0 || fstat(fd, &st) || st.st_size % 4096)
            return 2;
        size_t size = st.st_size;
        void *map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (map == MAP_FAILED)
            return 3;
        size_t before = resident(map, size);
        if (posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED))
            return 4;
        size_t after = resident(map, size);
        printf("%s pages=%zu before=%zu after=%zu\n", name, size / 4096, before, after);
        munmap(map, size);
        close(fd);
    }
}
