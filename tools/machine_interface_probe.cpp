#include <errno.h>
#include <fcntl.h>
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/types.h>
#include <unistd.h>
#include <string>
#include <vector>

static int perf_open(perf_event_attr & attr, int pid, int cpu, int group_fd, unsigned long flags) {
    return static_cast<int>(syscall(__NR_perf_event_open, &attr, pid, cpu, group_fd, flags));
}

static void probe_perf(uint32_t type, uint64_t config, const char * name) {
    perf_event_attr attr{};
    attr.type = type;
    attr.size = sizeof(attr);
    attr.config = config;
    attr.disabled = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    int fd = perf_open(attr, 0, -1, -1, 0);
    if (fd < 0) {
        printf("perf %s open_errno=%d (%s)\n", name, errno, strerror(errno));
        return;
    }
    ioctl(fd, PERF_EVENT_IOC_RESET, 0);
    ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
    volatile uint64_t value = 0;
    for (int i = 0; i < 1000000; ++i) value = value * 1664525 + 1013904223;
    ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    uint64_t count = 0;
    ssize_t bytes = read(fd, &count, sizeof(count));
    printf("perf %s available read_bytes=%zd count=%llu checksum=%llu\n", name, bytes,
        static_cast<unsigned long long>(count), static_cast<unsigned long long>(value));
    close(fd);
}

static void probe_pagemap(const char * model) {
    const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    int fd = open(model, O_RDONLY);
    if (fd < 0) {
        printf("pagemap model_open_errno=%d (%s)\n", errno, strerror(errno));
        return;
    }
    struct stat st{};
    fstat(fd, &st);
    const size_t length = 256 * page;
    void * mapping = mmap(nullptr, length, PROT_READ, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        printf("pagemap mmap_errno=%d (%s)\n", errno, strerror(errno));
        close(fd);
        return;
    }
    volatile uint8_t sum = 0;
    for (size_t i = 0; i < length; i += page) sum += static_cast<const uint8_t *>(mapping)[i];
    int pagemap = open("/proc/self/pagemap", O_RDONLY);
    if (pagemap < 0) {
        printf("pagemap open_errno=%d (%s)\n", errno, strerror(errno));
        munmap(mapping, length);
        close(fd);
        return;
    }
    std::vector<uint64_t> entries(length / page);
    ssize_t bytes = pread(pagemap, entries.data(), entries.size() * sizeof(uint64_t),
        reinterpret_cast<uintptr_t>(mapping) / page * sizeof(uint64_t));
    size_t present = 0;
    size_t soft_dirty = 0;
    size_t file_shared = 0;
    size_t pfn_nonzero = 0;
    size_t exclusive = 0;
    if (bytes == static_cast<ssize_t>(entries.size() * sizeof(uint64_t))) {
        for (uint64_t entry : entries) {
            present += (entry >> 63) & 1;
            soft_dirty += (entry >> 55) & 1;
            file_shared += (entry >> 61) & 1;
            exclusive += (entry >> 56) & 1;
            pfn_nonzero += (entry & ((1ULL << 55) - 1)) != 0;
        }
    }
    printf("pagemap bytes=%zd pages=%zu present=%zu soft_dirty=%zu file_shared=%zu exclusive=%zu pfn_nonzero=%zu checksum=%u\n",
        bytes, entries.size(), present, soft_dirty, file_shared, exclusive, pfn_nonzero, sum);
    close(pagemap);
    munmap(mapping, length);
    close(fd);
}

int main(int argc, char ** argv) {
    probe_perf(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, "cpu_cycles");
    probe_perf(PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS, "instructions");
    probe_perf(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_REFERENCES, "cache_references");
    probe_perf(PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES, "cache_misses");
    probe_perf(PERF_TYPE_HARDWARE, PERF_COUNT_HW_STALLED_CYCLES_FRONTEND, "stalled_frontend");
    probe_perf(PERF_TYPE_HARDWARE, PERF_COUNT_HW_STALLED_CYCLES_BACKEND, "stalled_backend");
    probe_perf(PERF_TYPE_SOFTWARE, PERF_COUNT_SW_PAGE_FAULTS, "page_faults");
    probe_perf(PERF_TYPE_SOFTWARE, PERF_COUNT_SW_PAGE_FAULTS_MAJ, "major_faults");
    if (argc > 1) probe_pagemap(argv[1]);
    return 0;
}
