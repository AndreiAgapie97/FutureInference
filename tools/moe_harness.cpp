#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct trace_state {
    FILE * file = nullptr;
    int cycle = -1;
    int token = -1;
    const char * phase = "init";
};

struct cycle_result {
    int cycle;
    int prompt_tokens;
    int generated_tokens;
    double wall_seconds;
    double prompt_seconds;
    double generation_seconds;
    std::string output;
};

static int env_int(const char * name, int fallback) {
    const char * value = getenv(name);
    return value ? std::stoi(value) : fallback;
}

static std::string json_escape(const std::string & input) {
    std::string output;
    char buffer[7];
    for (unsigned char c : input) {
        switch (c) {
            case '"': output += "\\\""; break;
            case '\\': output += "\\\\"; break;
            case '\b': output += "\\b"; break;
            case '\f': output += "\\f"; break;
            case '\n': output += "\\n"; break;
            case '\r': output += "\\r"; break;
            case '\t': output += "\\t"; break;
            default:
                if (c < 0x20) {
                    snprintf(buffer, sizeof(buffer), "\\u%04x", c);
                    output += buffer;
                } else {
                    output += static_cast<char>(c);
                }
        }
    }
    return output;
}

static size_t tensor_element_offset(const ggml_tensor * tensor, int64_t index) {
    size_t offset = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        const int64_t coordinate = index % tensor->ne[i];
        index /= tensor->ne[i];
        offset += coordinate * tensor->nb[i];
    }
    return offset;
}

static void read_tensor_element(const ggml_tensor * tensor, int64_t index, void * output) {
    const size_t offset = tensor_element_offset(tensor, index);
    const size_t size = ggml_element_size(tensor);
    if (ggml_backend_buffer_is_host(tensor->buffer)) {
        memcpy(output, static_cast<const uint8_t *>(tensor->data) + offset, size);
    } else {
        ggml_backend_tensor_get(tensor, output, offset, size);
    }
}

static bool trace_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    int topk_layer = -1;
    int probs_layer = -1;
    int topk_end = 0;
    int probs_end = 0;
    const bool topk = sscanf(tensor->name, "ffn_moe_topk-%d%n", &topk_layer, &topk_end) == 1 && tensor->name[topk_end] == '\0';
    const bool probs = !topk && sscanf(tensor->name, "ffn_moe_probs-%d%n", &probs_layer, &probs_end) == 1 && tensor->name[probs_end] == '\0';
    if (ask) {
        return topk || probs;
    }
    if (!topk && !probs) {
        return true;
    }

    auto * state = static_cast<trace_state *>(user_data);
    if (!state->file) {
        return true;
    }

    const int layer = topk ? topk_layer : probs_layer;
    fprintf(state->file, "{\"cycle\":%d,\"token\":%d,\"phase\":\"%s\",\"kind\":\"%s\",\"layer\":%d,\"name\":\"%s\",\"type\":\"%s\",\"ne\":[",
            state->cycle, state->token, state->phase, topk ? "topk" : "probs", layer, tensor->name, ggml_type_name(tensor->type));
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        fprintf(state->file, "%s%lld", i ? "," : "", static_cast<long long>(tensor->ne[i]));
    }
    fprintf(state->file, "],\"data\":[");

    const int64_t count = ggml_nelements(tensor);
    if (topk && tensor->type == GGML_TYPE_I32) {
        std::vector<int32_t> values(count);
        for (int64_t i = 0; i < count; ++i) {
            read_tensor_element(tensor, i, &values[i]);
            fprintf(state->file, "%s%d", i ? "," : "", values[i]);
        }
    } else if (probs && tensor->type == GGML_TYPE_F32) {
        std::vector<float> values(count);
        for (int64_t i = 0; i < count; ++i) {
            read_tensor_element(tensor, i, &values[i]);
            fprintf(state->file, "%s%.9g", i ? "," : "", values[i]);
        }
    } else {
        fprintf(state->file, "\"unsupported\"");
    }
    fprintf(state->file, "]}\n");
    return true;
}

static void batch_set_tokens(llama_batch_ext * batch, const llama_token * tokens, int32_t count, llama_pos start) {
    llama_batch_ext_clear(batch);
    for (int32_t i = 0; i < count; ++i) {
        const int32_t index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (index < 0) {
            fprintf(stderr, "failed to add token to batch: %d\n", index);
            exit(1);
        }
        const llama_pos position = start + i;
        if (!llama_batch_ext_set_pos(batch, index, &position)) {
            fprintf(stderr, "failed to set token position\n");
            exit(1);
        }
    }
    if (!llama_batch_ext_set_output_logits(batch, count - 1, true)) {
        fprintf(stderr, "failed to enable output logits\n");
        exit(1);
    }
}

static std::string format_prompt(llama_model * model, const common_params & params) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) {
        return params.system_prompt + params.prompt;
    }

    std::vector<llama_chat_message> messages;
    if (!params.system_prompt.empty()) {
        messages.push_back({"system", params.system_prompt.c_str()});
    }
    messages.push_back({"user", params.prompt.c_str()});

    std::vector<char> formatted(std::max<size_t>(4096, 4 * (params.system_prompt.size() + params.prompt.size()) + 1024));
    int32_t size = llama_chat_apply_template(tmpl, messages.data(), messages.size(), true, formatted.data(), formatted.size());
    if (size > static_cast<int32_t>(formatted.size())) {
        formatted.resize(size + 1);
        size = llama_chat_apply_template(tmpl, messages.data(), messages.size(), true, formatted.data(), formatted.size());
    }
    if (size < 0) {
        fprintf(stderr, "failed to apply chat template: %d\n", size);
        exit(1);
    }
    return std::string(formatted.data(), size);
}

static void write_results(const std::string & path, const common_params & params, double load_seconds, const std::vector<cycle_result> & cycles) {
    FILE * file = path.empty() ? stdout : fopen(path.c_str(), "w");
    if (!file) {
        fprintf(stderr, "failed to open result path: %s\n", path.c_str());
        exit(1);
    }
    fprintf(file, "{\n");
    fprintf(file, "  \"model_load_seconds\": %.6f,\n", load_seconds);
    fprintf(file, "  \"config\": {\n");
    fprintf(file, "    \"threads\": %d,\n", params.cpuparams.n_threads);
    fprintf(file, "    \"threads_batch\": %d,\n", params.cpuparams_batch.n_threads);
    fprintf(file, "    \"poll\": %u,\n", params.cpuparams.poll);
    fprintf(file, "    \"strict_cpu\": %s,\n", params.cpuparams.strict_cpu ? "true" : "false");
    fprintf(file, "    \"context\": %d,\n", params.n_ctx);
    fprintf(file, "    \"batch\": %d,\n", params.n_batch);
    fprintf(file, "    \"ubatch\": %d,\n", params.n_ubatch);
    fprintf(file, "    \"load_mode\": \"%s\",\n", llama_load_mode_name(params.load_mode));
    fprintf(file, "    \"no_host\": %s,\n", params.no_host ? "true" : "false");
    fprintf(file, "    \"repack\": %s,\n", params.no_extra_bufts ? "false" : "true");
    fprintf(file, "    \"flash_attn\": \"%s\",\n", llama_flash_attn_type_name(params.flash_attn_type));
    fprintf(file, "    \"cache_type_k\": \"%s\",\n", ggml_type_name(params.cache_type_k));
    fprintf(file, "    \"cache_type_v\": \"%s\"\n", ggml_type_name(params.cache_type_v));
    fprintf(file, "  },\n  \"cycles\": [\n");
    for (size_t i = 0; i < cycles.size(); ++i) {
        const auto & cycle = cycles[i];
        const double wall = cycle.wall_seconds;
        fprintf(file, "    {\"cycle\":%d,\"prompt_tokens\":%d,\"generated_tokens\":%d,\"wall_seconds\":%.6f,\"prompt_seconds\":%.6f,\"generation_seconds\":%.6f,\"end_to_end_tps\":%.6f,\"prompt_tps\":%.6f,\"generation_tps\":%.6f,\"output\":\"%s\"}%s\n",
                cycle.cycle, cycle.prompt_tokens, cycle.generated_tokens, wall, cycle.prompt_seconds, cycle.generation_seconds,
                cycle.generated_tokens / wall, cycle.prompt_tokens / cycle.prompt_seconds,
                cycle.generated_tokens / cycle.generation_seconds, json_escape(cycle.output).c_str(), i + 1 == cycles.size() ? "" : ",");
    }
    fprintf(file, "  ]\n}\n");
    if (!path.empty()) {
        fclose(file);
    }
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_init();

    common_params params;
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    if (params.prompt.empty() || params.n_predict <= 0) {
        fprintf(stderr, "a non-empty --prompt and positive --predict are required\n");
        return 1;
    }

    const int measured_cycles = env_int("MOE_HARNESS_CYCLES", 3);
    const int warmup_cycles = env_int("MOE_HARNESS_WARMUP", 1);
    const std::string output_path = getenv("MOE_HARNESS_OUTPUT") ? getenv("MOE_HARNESS_OUTPUT") : "";
    const std::string trace_path = getenv("MOE_HARNESS_TRACE") ? getenv("MOE_HARNESS_TRACE") : "";
    if (measured_cycles <= 0 || warmup_cycles < 0) {
        fprintf(stderr, "invalid cycle counts\n");
        return 1;
    }
    if (params.n_ctx <= 0) {
        params.n_ctx = 1024;
    }
    params.fit_params = false;
    params.warmup = false;

    trace_state trace;
    if (!trace_path.empty()) {
        trace.file = fopen(trace_path.c_str(), "w");
        if (!trace.file) {
            fprintf(stderr, "failed to open trace path: %s\n", trace_path.c_str());
            return 1;
        }
        params.cb_eval = trace_callback;
        params.cb_eval_user_data = &trace;
    }

    const int64_t load_start = ggml_time_us();
    llama_backend_init();
    llama_numa_init(params.numa);
    auto init = common_init_from_params(params);
    auto * model = init->model();
    auto * ctx = init->context();
    if (!model || !ctx) {
        fprintf(stderr, "failed to initialize model or context\n");
        return 1;
    }
    const double load_seconds = (ggml_time_us() - load_start) / 1000000.0;

    auto sampler_params = llama_sampler_chain_default_params();
    sampler_params.no_perf = false;
    llama_sampler * sampler = llama_sampler_chain_init(sampler_params);
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());
    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<cycle_result> results;
    for (int cycle = 0; cycle < warmup_cycles + measured_cycles; ++cycle) {
        trace.cycle = cycle;
        trace.token = -1;
        const int64_t cycle_start = ggml_time_us();
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_sampler_reset(sampler);
        llama_perf_context_reset(ctx);

        const std::string formatted = format_prompt(model, params);
        const bool add_bos = llama_vocab_get_add_bos(vocab);
        std::vector<llama_token> prompt_tokens = common_tokenize(ctx, formatted, add_bos, true);
        if (prompt_tokens.empty() || static_cast<int32_t>(prompt_tokens.size()) > params.n_batch) {
            fprintf(stderr, "invalid prompt token count: %zu\n", prompt_tokens.size());
            return 1;
        }

        trace.phase = "prompt";
        batch_set_tokens(batch, prompt_tokens.data(), prompt_tokens.size(), 0);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "prompt decode failed\n");
            return 1;
        }
        const int64_t prompt_end = ggml_time_us();

        std::string output;
        int generated = 0;
        while (generated < params.n_predict) {
            const llama_token token = llama_sampler_sample(sampler, ctx, -1);
            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }
            output += common_token_to_piece(ctx, token, true);
            ++generated;
            if (generated >= params.n_predict) {
                break;
            }
            trace.phase = "generate";
            trace.token = generated;
            batch_set_tokens(batch, &token, 1, prompt_tokens.size() + generated - 1);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                fprintf(stderr, "generation decode failed\n");
                return 1;
            }
        }
        const int64_t cycle_end = ggml_time_us();

        if (cycle >= warmup_cycles) {
            const double prompt_seconds = (prompt_end - cycle_start) / 1000000.0;
            const double generation_seconds = (cycle_end - prompt_end) / 1000000.0;
            const double wall_seconds = (cycle_end - cycle_start) / 1000000.0;
            results.push_back({cycle, static_cast<int>(prompt_tokens.size()), generated, wall_seconds, prompt_seconds, generation_seconds, output});
            fprintf(stderr, "cycle=%d prompt=%d generated=%d wall=%.3fs e2e=%.2ft/s prompt=%.2ft/s generation=%.2ft/s\n",
                    cycle, static_cast<int>(prompt_tokens.size()), generated, wall_seconds,
                    generated / wall_seconds, prompt_tokens.size() / prompt_seconds, generated / generation_seconds);
        }
    }

    write_results(output_path, params, load_seconds, results);
    llama_batch_ext_free(batch);
    llama_sampler_free(sampler);
    init.reset();
    llama_backend_free();
    if (trace.file) {
        fclose(trace.file);
    }
    return 0;
}
