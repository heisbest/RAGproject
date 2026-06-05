#include "generationengine.h"
#include <cstring>
#include <iostream>
#include <stdexcept>

GenerationEngine::GenerationEngine(LlamaModelBase& model)
    : model_(model) {}

// 基于检索片段组装 ChatML Prompt 并流式生成回答
std::string GenerationEngine::generateStream(const std::string& query, const std::vector<Chunk>& chunks)
{
    llama_memory_clear(llama_get_memory(model_.ctx_), true);

    std::string context;
    for (const auto& c : chunks) {
        context += "[" + c.metadata + "] " + c.text + "\n";
    }

    const std::string system_msg =
        "你是一个严谨的小说阅读助手。请你【必须并且只能】根据下面提供的[参考上下文]来回答用户的问题。"
        "如果上下文中有答案，请详细回答并引用出处；如果上下文中没有提到相关信息，请直接回答\"根据当前片段无法得出答案\"。";

    std::string prompt =
        "<|im_start|>system\n" + system_msg +
        "\n<|im_start|>user\n[参考上下文]：\n" + context +
        "用户问题：" + query + "<|im_end|>\n<|im_start|>assistant\n";

    auto tokens = model_.tokenize(prompt);
    if (tokens.empty()) {
        return "";
    }

    const int n_ctx = static_cast<int>(llama_n_ctx(model_.ctx_));
    if (static_cast<int>(tokens.size()) >= n_ctx) {
        std::cerr << "警告：Prompt 超出上下文窗口，跳过本次推理" << std::endl;
        return "";
    }

    llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
    if (batch.logits) {
        std::memset(batch.logits, 0, static_cast<size_t>(batch.n_tokens) * sizeof(int8_t));
        batch.logits[batch.n_tokens - 1] = 1;
    }

    if (llama_decode(model_.ctx_, batch) != 0) {
        std::cerr << "错误：llama_decode prefill 失败" << std::endl;
        return "";
    }

    auto sparams = llama_sampler_chain_default_params();
    llama_sampler* sampler = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40));
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9f, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.7f));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

    const llama_vocab* vocab = llama_model_get_vocab(model_.model_);
    std::string output;
    const int max_output_tokens = 512;

    for (int i = 0; i < max_output_tokens; ++i) {
        llama_token new_token = llama_sampler_sample(sampler, model_.ctx_, -1);
        if (llama_vocab_is_eog(vocab, new_token)) {
            break;
        }

        char buf[256];
        const int n = llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, true);
        if (n > 0) {
            std::string piece(buf, static_cast<size_t>(n));
            std::cout << piece << std::flush;
            output += piece;
        }

        llama_batch next = llama_batch_get_one(&new_token, 1);
        if (llama_decode(model_.ctx_, next) != 0) {
            std::cerr << "错误：llama_decode 生成阶段失败" << std::endl;
            break;
        }
    }

    llama_sampler_free(sampler);
    return output;
}
