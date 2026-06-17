#include "embeddingengine.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

// 构造
EmbeddingEngine::EmbeddingEngine(const AppConfig &cfg)
    : LlamaModelBase(cfg, ModelMode::Emb, cfg.emb_path) {}

// 清理utf8
std::string EmbeddingEngine::fixUtf8(const std::string &s) {
    std::string o; o.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        unsigned char c = (unsigned char)s[i];
        size_t len = 1;
        if ((c & 0x80) == 0) len = 1;
        else if ((c & 0xE0) == 0xC0 && i+1 < s.size()) len = 2;
        else if ((c & 0xF0) == 0xE0 && i+2 < s.size()) len = 3;
        else if ((c & 0xF8) == 0xF0 && i+3 < s.size()) len = 4;
        else { ++i; continue; }
        o.append(s, i, len); i += len;
    }
    return o;
}

// batch塞token
void EmbeddingEngine::putTok(llama_batch &b, llama_token t, llama_pos p, llama_seq_id sid, bool logit) {
    b.token[b.n_tokens] = t;
    b.pos[b.n_tokens] = p;
    b.n_seq_id[b.n_tokens] = 1;
    b.seq_id[b.n_tokens][0] = sid;
    b.logits[b.n_tokens] = logit ? 1 : 0;
    ++b.n_tokens;
}

// l2归一化
void EmbeddingEngine::normVec(std::vector<float> &v) {
    double sum = 0;
    for (float x : v) sum += x * x;
    if (sum <= 0) return;
    float inv = (float)(1.0 / std::sqrt(sum));
    for (float &x : v) x *= inv;
}

// 算向量
std::vector<float> EmbeddingEngine::embed(const std::string &text) {
    std::string clean = fixUtf8(text);
    std::vector<llama_token> tokens = tok(clean);
    int lim = std::min({(int)tokens.size(), (int)llama_n_ctx(ctx()), (int)llama_n_batch(ctx())});
    if (lim <= 0) return std::vector<float>((size_t)llama_model_n_embd(mdl_), 0.f);
    tokens.resize((size_t)lim);
    llama_memory_clear(llama_get_memory(ctx()), true);
    llama_batch batch = llama_batch_init(lim, 0, 1);
    for (int i = 0; i < lim; ++i) putTok(batch, tokens[(size_t)i], i, 0, i == lim - 1);
    if (llama_decode(ctx(), batch) != 0) { llama_batch_free(batch); throw std::runtime_error("embed decode挂了"); }
    int dim = llama_model_n_embd(mdl_);
    const float *raw = llama_get_embeddings_seq(ctx(), 0);
    if (!raw) raw = llama_get_embeddings(ctx());
    if (!raw) { llama_batch_free(batch); throw std::runtime_error("拿不到向量"); }
    std::vector<float> out((size_t)dim);
    std::copy(raw, raw + dim, out.begin());
    normVec(out);
    llama_batch_free(batch);
    return out;
}
