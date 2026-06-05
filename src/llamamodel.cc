#include "llamamodel.h"
#include <cstring>
#include <iostream>
//函数零：构造函数
LlamaModelBase::LlamaModelBase(const std::string& model_path,int n_ctx,int n_threads): model_(nullptr), ctx_(nullptr),n_ctx_(n_ctx), n_threads_(n_threads)
{
    // 使用推荐的默认参数加载模型
    auto model_params = llama_model_default_params();

    model_ = llama_model_load_from_file(model_path.c_str(), model_params);
    if(!model_) throw std::runtime_error("加载模型失败: " + model_path);

    // 使用推荐的上下文默认参数创建上下文
    auto ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(n_ctx_);
    ctx_params.n_threads = static_cast<int32_t>(n_threads_);
    ctx_params.embeddings = true;
    ctx_params.pooling_type = LLAMA_POOLING_TYPE_NONE;

    ctx_ = llama_init_from_model(model_, ctx_params);
    if(!ctx_) throw std::runtime_error("创建上下文失败");
}
//函数一：析构函数
LlamaModelBase::~LlamaModelBase()
{
    if(ctx_) { llama_free(ctx_); ctx_ = nullptr; }
    if(model_) { llama_model_free(model_); model_ = nullptr; }
}
//函数二：分词函数
std::vector<llama_token> LlamaModelBase::tokenize(const std::string& text, bool add_bos)
{
    const llama_vocab * vocab = llama_model_get_vocab(model_);
    int32_t need = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), nullptr, 0, add_bos, true);
    if(need == INT32_MIN) throw std::runtime_error("tokenize: overflow or error");
    if(need < 0) need = -need;
    std::vector<llama_token> tokens(static_cast<size_t>(need));
    int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), tokens.data(), (int32_t)tokens.size(), add_bos, true);
    if(n < 0) throw std::runtime_error("tokenize 失败");
    tokens.resize((size_t)n);
    return tokens;
}
