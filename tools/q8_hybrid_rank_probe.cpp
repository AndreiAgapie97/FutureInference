#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <numeric>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

static constexpr int64_t MOD = 2147483647LL;

struct projection {
    std::string name;
    size_t offset;
    int k;
    int rows;
    int experts;
};

struct exact_value {
    int64_t coefficient;
    int exponent;
};

static __int128 scale_power_of_two(__int128 value, int shift) {
    return value * (static_cast<__int128>(1) << shift);
}

static int64_t mod_normalize(__int128 value) {
    int64_t result = static_cast<int64_t>(value % MOD);
    if (result < 0) result += MOD;
    return result;
}

static int64_t mod_multiply(int64_t a, int64_t b) {
    return static_cast<int64_t>((static_cast<__int128>(a) * b) % MOD);
}

static int64_t mod_power(int64_t value, int64_t exponent) {
    int64_t result = 1;
    while (exponent > 0) {
        if (exponent & 1) result = mod_multiply(result, value);
        value = mod_multiply(value, value);
        exponent >>= 1;
    }
    return result;
}

static int64_t determinant(std::vector<int64_t> matrix, int n) {
    for (auto & value : matrix) value = mod_normalize(value);
    int64_t result = 1;
    for (int column = 0; column < n; ++column) {
        int pivot = column;
        while (pivot < n && matrix[pivot * n + column] == 0) ++pivot;
        if (pivot == n) return 0;
        if (pivot != column) {
            for (int j = 0; j < n; ++j) {
                std::swap(matrix[column * n + j], matrix[pivot * n + j]);
            }
            result = result == 0 ? 0 : MOD - result;
        }
        const int64_t diagonal = matrix[column * n + column];
        result = mod_multiply(result, diagonal);
        const int64_t inverse = mod_power(diagonal, MOD - 2);
        for (int row = column + 1; row < n; ++row) {
            const int64_t factor = mod_multiply(matrix[row * n + column], inverse);
            if (factor == 0) continue;
            for (int j = column + 1; j < n; ++j) {
                const int64_t product = mod_multiply(factor, matrix[column * n + j]);
                int64_t value = matrix[row * n + j] - product;
                if (value < 0) value += MOD;
                matrix[row * n + j] = value;
            }
        }
    }
    return result;
}

static exact_value fp16_times_int8(uint16_t scale, int8_t code) {
    const int exponent_bits = (scale >> 10) & 31;
    const int fraction = scale & 1023;
    if (exponent_bits == 31) {
        fprintf(stderr, "non-finite FP16 scale\n");
        exit(2);
    }
    int exponent = -24;
    int64_t mantissa = fraction;
    if (exponent_bits != 0) {
        mantissa = 1024 + fraction;
        exponent = exponent_bits - 25;
    }
    if ((scale & 0x8000) != 0) mantissa = -mantissa;
    return {mantissa * static_cast<int64_t>(code), exponent};
}

static exact_value subtract_exact(exact_value a, exact_value b) {
    if (a.coefficient == 0) {
        b.coefficient = -b.coefficient;
        return b;
    }
    if (b.coefficient == 0) return a;
    const int exponent = std::min(a.exponent, b.exponent);
    const __int128 ac = scale_power_of_two(a.coefficient, a.exponent - exponent);
    const __int128 bc = scale_power_of_two(b.coefficient, b.exponent - exponent);
    const __int128 coefficient = ac - bc;
    if (coefficient < INT64_MIN || coefficient > INT64_MAX) {
        fprintf(stderr, "exact coefficient overflow\n");
        exit(2);
    }
    return {static_cast<int64_t>(coefficient), exponent};
}

static exact_value read_value(const uint8_t * mapping, const projection & p, int expert, int row, int column) {
    const size_t row_bytes = static_cast<size_t>(p.k / 32) * 34;
    const size_t expert_bytes = row_bytes * p.rows;
    const uint8_t * tensor = mapping + p.offset + static_cast<size_t>(expert) * expert_bytes;
    const uint8_t * block = tensor + static_cast<size_t>(row) * row_bytes + static_cast<size_t>(column / 32) * 34;
    uint16_t scale = 0;
    memcpy(&scale, block, sizeof(scale));
    const int8_t code = static_cast<int8_t>(block[2 + column % 32]);
    return fp16_times_int8(scale, code);
}

static bool self_test() {
    if (determinant({1, 0, 0, 1}, 2) != 1) return false;
    if (determinant({1, 2, 2, 4}, 2) != 0) return false;
    if (determinant({1, 2, 3, 0, 1, 4, 5, 6, 0}, 3) != 1) return false;
    std::mt19937_64 determinant_random(9876);
    for (int test = 0; test < 10000; ++test) {
        std::vector<int64_t> matrix(9);
        for (auto & value : matrix) value = static_cast<int>(determinant_random() % 41) - 20;
        const int64_t exact = matrix[0] * (matrix[4] * matrix[8] - matrix[5] * matrix[7])
            - matrix[1] * (matrix[3] * matrix[8] - matrix[5] * matrix[6])
            + matrix[2] * (matrix[3] * matrix[7] - matrix[4] * matrix[6]);
        const int64_t actual = determinant(matrix, 3);
        const int64_t expected = mod_normalize(exact);
        if (actual != expected) {
            fprintf(stderr, "determinant mismatch test=%d actual=%lld expected=%lld exact=%lld matrix=", test,
                static_cast<long long>(actual), static_cast<long long>(expected), static_cast<long long>(exact));
            for (const int64_t value : matrix) fprintf(stderr, "%lld,", static_cast<long long>(value));
            fprintf(stderr, "\n");
            return false;
        }
    }
    const exact_value one = fp16_times_int8(0x3c00, 1);
    const exact_value two = fp16_times_int8(0x3c00, 2);
    const exact_value half = fp16_times_int8(0x3800, 1);
    if (one.coefficient != 1024 || one.exponent != -10) return false;
    if (two.coefficient != 2048 || two.exponent != -10) return false;
    if (half.coefficient != 1024 || half.exponent != -11) return false;
    const exact_value difference = subtract_exact(two, half);
    if (difference.coefficient != 3072 || difference.exponent != -11) return false;
    for (uint32_t bits = 0; bits <= 0xffff; ++bits) {
        if (((bits >> 10) & 31) == 31) continue;
        const uint16_t scale = static_cast<uint16_t>(bits);
        _Float16 half_float;
        memcpy(&half_float, &scale, sizeof(scale));
        const float scale_float = static_cast<float>(half_float);
        for (int code : {-128, -1, 0, 1, 127}) {
            const exact_value value = fp16_times_int8(scale, static_cast<int8_t>(code));
            const long double actual = std::ldexp(static_cast<long double>(value.coefficient), value.exponent);
            const long double expected = static_cast<long double>(scale_float) * code;
            if (actual != expected) return false;
        }
    }
    std::mt19937_64 random(12345);
    for (int i = 0; i < 10000; ++i) {
        uint16_t a_bits = static_cast<uint16_t>(random());
        uint16_t b_bits = static_cast<uint16_t>(random());
        if (((a_bits >> 10) & 31) == 31) a_bits ^= 0x0400;
        if (((b_bits >> 10) & 31) == 31) b_bits ^= 0x0400;
        _Float16 a_half;
        _Float16 b_half;
        memcpy(&a_half, &a_bits, sizeof(a_bits));
        memcpy(&b_half, &b_bits, sizeof(b_bits));
        const int8_t a_code = static_cast<int8_t>(random());
        const int8_t b_code = static_cast<int8_t>(random());
        const exact_value a = fp16_times_int8(a_bits, a_code);
        const exact_value b = fp16_times_int8(b_bits, b_code);
        const exact_value c = subtract_exact(a, b);
        const long double actual = std::ldexp(static_cast<long double>(c.coefficient), c.exponent);
        const long double expected = static_cast<long double>(static_cast<float>(a_half)) * a_code
            - static_cast<long double>(static_cast<float>(b_half)) * b_code;
        if (actual != expected) return false;
    }
    return true;
}


struct scored_index {
    long double magnitude;
    uint32_t index;
};

struct drop_mask {
    std::vector<bool> entries;
    size_t count;
};

static drop_mask build_drop_mask(const uint8_t * mapping, const projection & p, int expert_a, int expert_b, bool difference, int percent) {
    const size_t count = static_cast<size_t>(p.rows) * p.k;
    std::vector<scored_index> scores(count);
    for (int row = 0; row < p.rows; ++row) {
        for (int column = 0; column < p.k; ++column) {
            exact_value value = read_value(mapping, p, expert_a, row, column);
            if (difference) value = subtract_exact(value, read_value(mapping, p, expert_b, row, column));
            const size_t index = static_cast<size_t>(row) * p.k + column;
            scores[index] = {std::fabs(std::ldexp(static_cast<long double>(value.coefficient), value.exponent)), static_cast<uint32_t>(index)};
        }
    }
    const size_t drop_count = count * static_cast<size_t>(percent) / 100;
    const auto better = [](const scored_index & a, const scored_index & b) {
        if (a.magnitude != b.magnitude) return a.magnitude > b.magnitude;
        return a.index < b.index;
    };
    if (drop_count > 0 && drop_count < count) {
        std::nth_element(scores.begin(), scores.begin() + drop_count, scores.end(), better);
    }
    std::vector<bool> dropped(count, false);
    for (size_t i = 0; i < drop_count; ++i) dropped[scores[i].index] = true;
    return {std::move(dropped), drop_count};
}


struct factor_pair {
    int first;
    int second;
};

static std::vector<factor_pair> factor_pairs(int value) {
    std::vector<factor_pair> result;
    for (int first = 2; first <= value / 2; ++first) {
        if (value % first == 0) result.push_back({first, value / first});
    }
    return result;
}

static exact_value read_rearranged(const uint8_t * mapping, const projection & p, int expert_a, int expert_b, bool difference,
        factor_pair row_factors, factor_pair column_factors, int rearranged_row, int rearranged_column, const std::vector<bool> & dropped) {
    const int i = rearranged_row / column_factors.first;
    const int j = rearranged_row % column_factors.first;
    const int k = rearranged_column / column_factors.second;
    const int l = rearranged_column % column_factors.second;
    const int row = i * row_factors.second + k;
    const int column = j * column_factors.second + l;
    exact_value value = read_value(mapping, p, expert_a, row, column);
    if (difference) value = subtract_exact(value, read_value(mapping, p, expert_b, row, column));
    const size_t full_index = static_cast<size_t>(row) * p.k + column;
    if (dropped[full_index]) value = {0, 0};
    return value;
}

static std::vector<int> random_indices(int count, int n, std::mt19937_64 & random) {
    std::uniform_int_distribution<int> distribution(0, count - 1);
    std::vector<int> result;
    result.reserve(n);
    while (static_cast<int>(result.size()) < n) {
        const int value = distribution(random);
        if (std::find(result.begin(), result.end(), value) == result.end()) result.push_back(value);
    }
    return result;
}

static int64_t kronecker_minor(const uint8_t * mapping, const projection & p, int expert_a, int expert_b, bool difference,
        factor_pair row_factors, factor_pair column_factors, int n, uint64_t seed, const std::vector<bool> & dropped) {
    const int rearranged_rows = row_factors.first * column_factors.first;
    const int rearranged_columns = row_factors.second * column_factors.second;
    if (n < 2 || n > rearranged_rows || n > rearranged_columns) return 0;
    std::mt19937_64 random(seed);
    const std::vector<int> rows = random_indices(rearranged_rows, n, random);
    const std::vector<int> columns = random_indices(rearranged_columns, n, random);

    std::vector<exact_value> values(static_cast<size_t>(n) * n);
    int minimum_exponent = 0;
    bool have_nonzero = false;
    for (int row = 0; row < n; ++row) {
        for (int column = 0; column < n; ++column) {
            exact_value value = read_rearranged(mapping, p, expert_a, expert_b, difference, row_factors, column_factors,
                rows[row], columns[column], dropped);
            values[static_cast<size_t>(row) * n + column] = value;
            if (value.coefficient != 0) {
                if (!have_nonzero || value.exponent < minimum_exponent) minimum_exponent = value.exponent;
                have_nonzero = true;
            }
        }
    }
    if (!have_nonzero) return 0;
    std::vector<int64_t> matrix(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i].coefficient == 0) {
            matrix[i] = 0;
            continue;
        }
        const int shift = values[i].exponent - minimum_exponent;
        if (shift < 0 || shift > 120) {
            fprintf(stderr, "unexpected exponent shift %d\n", shift);
            exit(2);
        }
        matrix[i] = mod_normalize(scale_power_of_two(values[i].coefficient, shift));
    }
    return determinant(std::move(matrix), n);
}


int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        if (!self_test()) return 2;
        printf("exact-value and determinant self-tests passed\n");
        return 0;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: %s MODEL LAYOUT\n", argv[0]);
        return 1;
    }
    if (!self_test()) {
        fprintf(stderr, "self-test failed\n");
        return 2;
    }
    std::ifstream input(argv[2]);
    int count = 0;
    input >> count;
    if (!input || count <= 0) {
        fprintf(stderr, "invalid layout\n");
        return 2;
    }
    std::vector<projection> projections(count);
    for (auto & p : projections) input >> p.name >> p.offset >> p.k >> p.rows >> p.experts;
    if (!input) {
        fprintf(stderr, "invalid layout\n");
        return 2;
    }
    const int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 2;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        perror("fstat");
        return 2;
    }
    if (st.st_size <= 0) {
        fprintf(stderr, "empty model\n");
        return 2;
    }
    const size_t file_size = static_cast<size_t>(st.st_size);
    for (const auto & p : projections) {
        if (p.k <= 0 || p.k % 32 != 0 || p.rows <= 0 || p.experts <= 0 || p.offset > file_size) {
            fprintf(stderr, "invalid projection %s\n", p.name.c_str());
            return 2;
        }
        const size_t row_bytes = static_cast<size_t>(p.k / 32) * 34;
        if (row_bytes > SIZE_MAX / static_cast<size_t>(p.rows)) {
            fprintf(stderr, "projection size overflow for %s\n", p.name.c_str());
            return 2;
        }
        const size_t expert_bytes = row_bytes * p.rows;
        if (expert_bytes > (file_size - p.offset) / static_cast<size_t>(p.experts)) {
            fprintf(stderr, "expert range exceeds the model mapping for %s\n", p.name.c_str());
            return 2;
        }
        const size_t elements = static_cast<size_t>(p.rows) * p.k;
        if (elements > UINT32_MAX) {
            fprintf(stderr, "projection has too many elements for %s\n", p.name.c_str());
            return 2;
        }
    }
    const auto * mapping = static_cast<const uint8_t *>(mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0));
    if (mapping == MAP_FAILED) {
        perror("mmap");
        return 2;
    }

    printf("[");
    bool first = true;
    for (size_t index = 0; index < projections.size(); ++index) {
        const auto & p = projections[index];
        const auto row_pairs = factor_pairs(p.rows);
        const auto column_pairs = factor_pairs(p.k);
        for (int mode = 0; mode < 2; ++mode) {
            const int expert_a = static_cast<int>((index * 11 + mode) % p.experts);
            const int expert_b = static_cast<int>((index * 11 + mode + 1) % p.experts);
            for (int percent : {1, 2, 3}) {
                const auto mask_start = std::chrono::steady_clock::now();
                drop_mask mask = build_drop_mask(mapping, p, expert_a, expert_b, mode == 1, percent);
                const double mask_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mask_start).count();
                size_t factor_index = 0;
                for (const auto & row_factors : row_pairs) {
                    for (const auto & column_factors : column_pairs) {
                        ++factor_index;
                        const int a = row_factors.first * column_factors.first;
                        const int b = row_factors.second * column_factors.second;
                        const double rank1_fraction = percent / 100.0 + static_cast<double>(a + b) / (static_cast<double>(a) * b);
                        if (rank1_fraction >= 0.04) continue;
                        for (int n : {2, 3, 5, 9, 17, 33}) {
                            if (n > a || n > b) continue;
                            for (int sample = 0; sample < 3; ++sample) {
                                const uint64_t seed = 42 + index * 1000000000 + mode * 100000000 + percent * 10000000
                                    + factor_index * 100000 + n * 100 + sample;
                                const auto start = std::chrono::steady_clock::now();
                                const int64_t det = kronecker_minor(mapping, p, expert_a, expert_b, mode == 1,
                                    row_factors, column_factors, n, seed, mask.entries);
                                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                                if (!first) printf(",");
                                first = false;
                                printf("{\"projection\":\"%s\",\"mode\":\"%s\",\"expert_a\":%d,\"expert_b\":%d,\"drop_percent\":%d,\"dropped_entries\":%zu,\"row_factor_a\":%d,\"row_factor_b\":%d,\"column_factor_a\":%d,\"column_factor_b\":%d,\"rearranged_rows\":%d,\"rearranged_columns\":%d,\"rank1_hybrid_fraction\":%.12f,\"n\":%d,\"sample\":%d,\"determinant_mod\":%lld,\"rank_lower_bound\":%d,\"elapsed_ms\":%.6f,\"mask_elapsed_ms\":%.3f}",
                                    p.name.c_str(), mode ? "difference" : "single", expert_a, expert_b, percent, mask.count,
                                    row_factors.first, row_factors.second, column_factors.first, column_factors.second, a, b,
                                    rank1_fraction, n, sample, static_cast<long long>(det), det != 0 ? n : 0, ms, mask_ms);
                            }
                        }
                    }
                }
            }
        }
    }
    printf("]\n");
    munmap(const_cast<uint8_t *>(mapping), file_size);
    close(fd);
    return 0;
}
