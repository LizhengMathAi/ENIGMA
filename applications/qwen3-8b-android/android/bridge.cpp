// One fresh process owns the original globals and working directory per graph.
#include <jni.h>
#include <sys/stat.h>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdio.h>
#include <string.h>
#include "main.cpp"

extern "C" JNIEXPORT jint JNICALL
Java_org_enigma_pixel_Worker_execute(JNIEnv *env, jclass, jstring path) {
    const char *dir = env->GetStringUTFChars(path, nullptr);
    if (!dir) return -1;
    int status = chdir(dir);
    env->ReleaseStringUTFChars(path, dir);
    if (status || getpagesize() != 4096) return -1;
    int fd = open("native.log", O_CREAT | O_WRONLY | O_TRUNC, 0600);
    if (fd < 0) return -2;
    dup2(fd, 1);
    dup2(fd, 2);
    close(fd);
    const char *files[] = {"weights.bin", "embed.bin", "lex.bin"};
    for (const char *name : files) {
        int fdesc = open(name, O_RDONLY);
        if (fdesc < 0) return -3;
        int advice = posix_fadvise(fdesc, 0, 0, POSIX_FADV_DONTNEED);
        dprintf(1, "cache hint %s %d\n", name, advice);
        close(fdesc);
    }
    char prog[] = "enigma", mode[] = GRAPH;
    char *args[] = {prog, mode, nullptr};
    return main(2, args);
}
