#pragma once

#include "config.h"
#include "llama.h"
#include <string>
#include <vector>

enum class ModelMode { Emb, Gen };

class LlamaModelBase {
public:
    LlamaModelBase(const AppConfig &cfg, ModelMode mode, const std::string &path);
    ~LlamaModelBase();
    LlamaModelBase(const LlamaModelBase &) = delete;
    LlamaModelBase &operator=(const LlamaModelBase &) = delete;

    llama_context *ctx() const { return ctx_; }
    llama_model *mdl() const { return mdl_; }
    const llama_vocab *voc() const { return voc_; }

protected:
    std::vector<llama_token> tok(const std::string &s) const;
    llama_model *mdl_ = nullptr;
    llama_context *ctx_ = nullptr;
    const llama_vocab *voc_ = nullptr;
};
