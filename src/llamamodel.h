#pragma once
#include <string>
#include <vector>
#include <stdexcept>
#include "config.h"
#include "llama.h"

class LlamaModelBase
{
public:
    LlamaModelBase(const std::string& model_path, int n_ctx, int n_threads);
    ~LlamaModelBase();
    LlamaModelBase(const LlamaModelBase&) = delete;
    LlamaModelBase& operator=(const LlamaModelBase&) = delete;
    LlamaModelBase(LlamaModelBase&&) noexcept = default;
    LlamaModelBase& operator=(LlamaModelBase&&) noexcept = default;
    std::vector<llama_token> tokenize(const std::string& text, bool add_bos=true);
    llama_model* model_;
    llama_context* ctx_;
private:
    int n_ctx_;
    int n_threads_;
};