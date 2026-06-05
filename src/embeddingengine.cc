#include "embeddingengine.h"
#include <algorithm>
#include <cstring>
#include <stdexcept>
//函数零：构造函数
EmbeddingEngine::EmbeddingEngine(LlamaModelBase& model): model_(model) {}
//函数一：清理输入文本中的无效 UTF-8 字符
std::string EmbeddingEngine::sanitizeUtf8(const std::string& text)
{
    std::string out;
    size_t i = 0;
    while(i < text.size())
    {
        unsigned char c = text[i];
        if(c < 0x80) { out += c; i++; continue; }
        else if((c & 0xE0) == 0xC0 && i+1 < text.size() && (text[i+1] & 0xC0) == 0x80)
            { out += text[i]; out += text[i+1]; i+=2; continue; }
        else if((c & 0xF0) == 0xE0 && i+2 < text.size() &&(text[i+1]&0xC0)==0x80 && (text[i+2]&0xC0)==0x80)
            { out += text[i]; out += text[i+1]; out += text[i+2]; i+=3; continue; }
        else if((c & 0xF8) == 0xF0 && i+3 < text.size() &&(text[i+1]&0xC0)==0x80 && (text[i+2]&0xC0)==0x80 && (text[i+3]&0xC0)==0x80)
            { out += text[i]; out += text[i+1]; out += text[i+2]; out += text[i+3]; i+=4; continue; }
        i++;
    }
    return out;
}
//函数二：生成文本向量
std::vector<float> EmbeddingEngine::generateEmbedding(const std::string& text)
{
    std::string clean = sanitizeUtf8(text);
    auto tokens = model_.tokenize(clean);
    if(tokens.empty()) return {};
    size_t limit = std::min(tokens.size(), (size_t)llama_n_ctx(model_.ctx_));
    tokens.resize(limit);
    llama_memory_clear(llama_get_memory(model_.ctx_), true);
    struct llama_batch batch = llama_batch_get_one(tokens.data(), (int)tokens.size());
    std::vector<int8_t> logits(tokens.size());
    std::memset(logits.data(), 0, logits.size() * sizeof(int8_t));
    logits[logits.size() - 1] = static_cast<int8_t>(1);
    batch.logits = logits.data();

    if(llama_decode(model_.ctx_, batch) < 0)
    {
        throw std::runtime_error("llama_decode失败");
    }
    int dim = llama_model_n_embd(model_.model_);
    std::vector<float> emb((size_t)dim);
    const float * seq_emb = llama_get_embeddings_seq(model_.ctx_, 0);
    const float * all_emb = llama_get_embeddings(model_.ctx_);
    const float * last_emb = llama_get_embeddings_ith(model_.ctx_, -1);
    const float * emb_ptr = seq_emb ? seq_emb : (all_emb ? all_emb : last_emb);
    if(!emb_ptr)
    {
        throw std::runtime_error("获取embedding失败");
    }
    std::memcpy(emb.data(), emb_ptr, (size_t)dim * sizeof(float));
    return emb;
}