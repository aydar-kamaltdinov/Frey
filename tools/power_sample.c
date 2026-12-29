// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

// Read Linux power_supply and cpufreq telemetry while the measured child
// is alive. Timestamps use the same clock as frey-run's unnamed markers.
// The gauges describe the device. They cannot identify a process or function.
// Usage: power_sample PID INTERVAL_MS [additional numeric sysfs files ...]
// Redirect stdout to a file. The optional columns keep their original units.

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

#define NS_PER_SECOND 1000000000LL
#define NS_PER_MS 1000000LL

static long positive(const char *text) {
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    if (errno || *end || value <= 0 || value > INT_MAX) {
        fprintf(stderr, "Expected a positive integer: %s\n", text);
        exit(EXIT_FAILURE);
    }
    return value;
}

static int64_t now_ns(void) {
    struct timespec time;
    if (clock_gettime(CLOCK_MONOTONIC, &time)) {
        perror("clock_gettime");
        exit(EXIT_FAILURE);
    }
    return time.tv_sec * NS_PER_SECOND + time.tv_nsec;
}

static int64_t reading(int fd, const char *path) {
    char text[64];
    ssize_t n = pread(fd, text, sizeof(text) - 1, 0);
    if (n <= 0) {
        fprintf(stderr, "Cannot read %s\n", path);
        exit(EXIT_FAILURE);
    }
    text[n] = 0;
    char *end;
    errno = 0;
    long long value = strtoll(text, &end, 10);
    if (errno || end == text || (*end && *end != '\n')) {
        fprintf(stderr, "Expected one number in %s\n", path);
        exit(EXIT_FAILURE);
    }
    return value;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s PID INTERVAL_MS [extra gauges ...]\n", argv[0]);
        return EXIT_FAILURE;
    }
    pid_t pid = (pid_t)positive(argv[1]);
    int64_t period = positive(argv[2]) * NS_PER_MS;
    const int count = argc - 1;
    const char **path = calloc(count, sizeof(*path));
    int *fd = calloc(count, sizeof(*fd));
    if (!path || !fd) return EXIT_FAILURE;
    path[0] = "/sys/class/power_supply/battery/current_now";
    path[1] = "/sys/class/power_supply/battery/voltage_now";
    for (int i = 2; i < count; ++i) path[i] = argv[i + 1];
    for (int i = 0; i < count; ++i) {
        fd[i] = open(path[i], O_RDONLY | O_CLOEXEC);
        if (fd[i] < 0) {
            perror(path[i]);
            return EXIT_FAILURE;
        }
    }
    printf("monotonic_ns\tcurrent_ua\tvoltage_uv");
    for (int i = 2; i < count; ++i) printf("\t%s", path[i]);
    putchar('\n');
    int64_t next = now_ns();
    while (kill(pid, 0) == 0) {
        int64_t start = now_ns();
        int64_t current = reading(fd[0], path[0]);
        int64_t voltage = reading(fd[1], path[1]);
        int64_t mid = start + (now_ns() - start) / 2;
        printf("%lld\t%lld\t%lld", (long long)mid, (long long)current, (long long)voltage);
        for (int i = 2; i < count; ++i)
            printf("\t%lld", (long long)reading(fd[i], path[i]));
        putchar('\n');
        if (fflush(stdout)) return EXIT_FAILURE;
        // Skip missed readings instead of collecting a burst after a delay.
        int64_t now = now_ns();
        next += ((now - next) / period + 1) * period;
        struct timespec deadline = {next / NS_PER_SECOND, next % NS_PER_SECOND};
        int error;
        do {
            error = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, NULL);
        } while (error == EINTR);
        if (error) {
            errno = error;
            perror("clock_nanosleep");
            return EXIT_FAILURE;
        }
    }
    if (errno != ESRCH) {
        perror("checking monitored PID");
        return EXIT_FAILURE;
    }
    for (int i = 0; i < count; ++i) close(fd[i]);
    free(fd);
    free(path);
    return EXIT_SUCCESS;
}
