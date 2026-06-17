#pragma once

#include "config.h"
#include "llamamodel.h"
#include <string>
#include <vector>

class EmbeddingEngine : public LlamaModelBase {
public:
    EmbeddingEngine(const AppConfig &cfg);
    std::vector<float> embed(const std::string &text);

private:
    static std::string fixUtf8(const std::string &s);
    static void putTok(llama_batch &b, llama_token t, llama_pos p, llama_seq_id sid, bool logit);
    static void normVec(std::vector<float> &v);
};
