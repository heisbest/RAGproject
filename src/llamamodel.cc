#include "llamamodel.h"
#include <fstream>
#include <stdexcept>

// 加载模型
LlamaModelBase::LlamaModelBase(const AppConfig &cfg, ModelMode mode, const std::string &path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("模型不存在:" + path);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = cfg.n_gpu;
    mdl_ = llama_model_load_from_file(path.c_str(), mp);
    if (!mdl_) throw std::runtime_error("加载失败:" + path);
    llama_context_params cp = llama_context_default_params();
    if (mode == ModelMode::Emb) {
        cp.n_ctx = (uint32_t)cfg.emb_ctx;
        cp.n_batch = (uint32_t)cfg.emb_batch;
        cp.n_ubatch = (uint32_t)cfg.emb_ubatch;
        cp.embeddings = true;
        cp.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    } else {
        cp.n_ctx = (uint32_t)cfg.gen_ctx;
        cp.n_batch = (uint32_t)cfg.gen_batch;
        cp.n_ubatch = (uint32_t)cfg.gen_ubatch;
        cp.embeddings = false;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
    }
    ctx_ = llama_init_from_model(mdl_, cp);
    if (!ctx_) { llama_model_free(mdl_); mdl_ = nullptr; throw std::runtime_error("建ctx失败:" + path); }
    voc_ = llama_model_get_vocab(mdl_);
}

// 释放资源
LlamaModelBase::~LlamaModelBase() {
    if (ctx_) { llama_free(ctx_); ctx_ = nullptr; }
    if (mdl_) { llama_model_free(mdl_); mdl_ = nullptr; }
}

// 分词
std::vector<llama_token> LlamaModelBase::tok(const std::string &s) const {
    int n = -llama_tokenize(voc_, s.c_str(), (int32_t)s.size(), NULL, 0, true, true);
    if (n <= 0) return {};
    std::vector<llama_token> out((size_t)n);
    if (llama_tokenize(voc_, s.c_str(), (int32_t)s.size(), out.data(), n, true, true) < 0)
        throw std::runtime_error("分词失败");
    return out;
}
