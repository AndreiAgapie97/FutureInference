#include "ggml-cpu.h"
#include "ggml-cpu/quants.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <omp.h>

struct projection {
    size_t offset;
    int k;
    int rows;
    int ids[8];
    size_t row_bytes;
    size_t expert_bytes;
    int output_offset;
};

struct usage_counters {
    long minor;
    long major;
    double user_seconds;
    double system_seconds;
};

static usage_counters read_usage() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return {
        usage.ru_minflt,
        usage.ru_majflt,
        usage.ru_utime.tv_sec + usage.ru_utime.tv_usec / 1e6,
        usage.ru_stime.tv_sec + usage.ru_stime.tv_usec / 1e6,
    };
}

int main(int argc, char ** argv) {
    if (argc < 6 || argc > 7) {
        fprintf(stderr, "usage: %s MODEL LAYOUT_8_EXPERTS THREADS ROUNDS read|dot [projection|stock]\n", argv[0]);
        return 1;
    }
    const char * path = argv[1];
    const char * layout_path = argv[2];
    const int thread_count = std::stoi(argv[3]);
    const int rounds = std::stoi(argv[4]);
    const std::string mode = argv[5];
    const std::string schedule = argc == 7 ? argv[6] : "projection";
    if (thread_count <= 0 || rounds <= 0 || (mode != "read" && mode != "dot") ||
            (schedule != "projection" && schedule != "stock")) {
        fprintf(stderr, "invalid benchmark arguments\n");
        return 1;
    }
    const bool read_only = mode == "read";
    const bool stock_schedule = schedule == "stock";

    std::ifstream input(layout_path);
    int count = 0;
    input >> count;
    if (count <= 0) {
        fprintf(stderr, "invalid layout\n");
        return 1;
    }
    std::vector<projection> projections(count);
    int total_rows = 0;
    int max_k = 0;
    size_t active_bytes = 0;
    size_t total_macs = 0;
    for (int p = 0; p < count; ++p) {
        auto & proj = projections[p];
        input >> proj.offset >> proj.k >> proj.rows;
        for (int & id : proj.ids) {
            input >> id;
        }
        if (!input || proj.k <= 0 || proj.k % 32 || proj.rows <= 0) {
            fprintf(stderr, "invalid projection %d\n", p);
            return 1;
        }
        proj.row_bytes = proj.k / 32 * sizeof(block_q8_0);
        proj.expert_bytes = proj.row_bytes * proj.rows;
        proj.output_offset = total_rows;
        total_rows += proj.rows * 8;
        max_k = std::max(max_k, proj.k);
        active_bytes += proj.expert_bytes * 8;
        total_macs += static_cast<size_t>(proj.rows) * 8 * proj.k;
    }

    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 1;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        perror("fstat");
        close(fd);
        return 1;
    }
    const size_t file_size = st.st_size;
    const auto * mapping = static_cast<const uint8_t *>(mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0));
    if (mapping == MAP_FAILED) {
        perror("mmap");
        close(fd);
        return 1;
    }
    for (const auto & proj : projections) {
        const int min_id = *std::min_element(proj.ids, proj.ids + 8);
        const int max_id = *std::max_element(proj.ids, proj.ids + 8);
        if (min_id < 0 || proj.offset % alignof(block_q8_0) != 0 || proj.offset > file_size ||
                proj.expert_bytes > (file_size - proj.offset) / static_cast<size_t>(max_id + 1)) {
            fprintf(stderr, "expert range exceeds the model mapping\n");
            munmap(const_cast<uint8_t *>(mapping), file_size);
            close(fd);
            return 1;
        }
    }

    std::vector<block_q8_0> synthetic_activation(max_k / 32);
    for (int b = 0; b < max_k / 32; ++b) {
        synthetic_activation[b].d = 0x3c00;
        for (int j = 0; j < 32; ++j) {
            synthetic_activation[b].qs[j] = static_cast<int8_t>(j + b);
        }
    }

    ggml_cpu_init();
    std::vector<block_q8_0> actual_activations;
    if (const char * activation_path = getenv("Q8_ACTIVATION")) {
        std::ifstream activation_input(activation_path, std::ios::binary);
        std::vector<float> values(max_k);
        activation_input.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float));
        if (!activation_input) {
            fprintf(stderr, "failed to read %d activation floats\n", max_k);
            munmap(const_cast<uint8_t *>(mapping), file_size);
            close(fd);
            return 1;
        }
        actual_activations.resize(count * (max_k / 32));
        for (int p = 0; p < count; ++p) {
            quantize_row_q8_0(values.data(), actual_activations.data() + p * (max_k / 32), projections[p].k);
        }
    }
    auto activation_for = [&](const projection & proj) {
        if (actual_activations.empty()) {
            return synthetic_activation.data();
        }
        return actual_activations.data() + (&proj - projections.data()) * (max_k / 32);
    };

    std::vector<float> output(total_rows);
    omp_set_num_threads(thread_count);
    printf("{\"threads\":%d,\"schedule\":\"%s\",\"mode\":\"%s\",\"active_bytes\":%zu,\"total_macs\":%zu,\"rounds\":[",
            thread_count, schedule.c_str(), mode.c_str(), active_bytes, total_macs);

    for (int round = 0; round < rounds; ++round) {
        const usage_counters before = read_usage();
        const auto start = std::chrono::steady_clock::now();
        long long sum = 0;
        #pragma omp parallel reduction(+:sum)
        {
            for (const auto & proj : projections) {
                if (stock_schedule) {
                    for (int selected = 0; selected < 8; ++selected) {
                        #pragma omp for schedule(static) nowait
                        for (int within = 0; within < proj.rows; ++within) {
                            const block_q8_0 * weight = reinterpret_cast<const block_q8_0 *>(mapping + proj.offset)
                                + proj.ids[selected] * (proj.expert_bytes / sizeof(block_q8_0))
                                + within * (proj.row_bytes / sizeof(block_q8_0));
                            const int row = proj.output_offset + selected * proj.rows + within;
                            if (read_only) {
                                const auto * bytes = reinterpret_cast<const uint8_t *>(weight);
                                for (size_t j = 0; j < proj.row_bytes; j += 64) {
                                    sum += bytes[j];
                                }
                            } else {
                                ggml_vec_dot_q8_0_q8_0(proj.k, &output[row], sizeof(float), weight, proj.row_bytes,
                                        activation_for(proj), sizeof(block_q8_0), 1);
                                sum += static_cast<long long>(output[row] * 1000.0f);
                            }
                        }
                    }
                    #pragma omp barrier
                } else {
                    #pragma omp for schedule(dynamic, 64)
                    for (int local = 0; local < proj.rows * 8; ++local) {
                        const int within = local % proj.rows;
                        const int selected = local / proj.rows;
                        const block_q8_0 * weight = reinterpret_cast<const block_q8_0 *>(mapping + proj.offset)
                            + proj.ids[selected] * (proj.expert_bytes / sizeof(block_q8_0))
                            + within * (proj.row_bytes / sizeof(block_q8_0));
                        const int row = proj.output_offset + local;
                        if (read_only) {
                            const auto * bytes = reinterpret_cast<const uint8_t *>(weight);
                            for (size_t j = 0; j < proj.row_bytes; j += 64) {
                                sum += bytes[j];
                            }
                        } else {
                            ggml_vec_dot_q8_0_q8_0(proj.k, &output[row], sizeof(float), weight, proj.row_bytes,
                                    activation_for(proj), sizeof(block_q8_0), 1);
                            sum += static_cast<long long>(output[row] * 1000.0f);
                        }
                    }
                }
            }
        }
        const auto end = std::chrono::steady_clock::now();
        const usage_counters after = read_usage();
        const double seconds = std::chrono::duration<double>(end - start).count();
        printf("%s{\"seconds\":%.6f,\"GBps\":%.6f,\"GMACs\":%.6f,\"minflt\":%ld,\"majflt\":%ld,\"user_s\":%.6f,\"sys_s\":%.6f,\"checksum\":%lld}",
                round ? "," : "", seconds, active_bytes / seconds / 1e9,
                static_cast<double>(total_macs) / seconds / 1e9,
                after.minor - before.minor, after.major - before.major,
                after.user_seconds - before.user_seconds, after.system_seconds - before.system_seconds, sum);
    }
    printf("]}\n");

    munmap(const_cast<uint8_t *>(mapping), file_size);
    close(fd);
    return 0;
}
