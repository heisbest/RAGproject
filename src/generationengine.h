#pragma once

#include "chunk.h"
#include "config.h"
#include "llamamodel.h"
#include "vectorDatabase.h"
#include <string>
#include <vector>

class GenerationEngine : public LlamaModelBase {
public:
    GenerationEngine(const AppConfig &cfg);
    void applyHot(const AppConfig &cfg);
    void gen(const std::string &q, const std::vector<RankHit> &hits);

private:
    int max_tok_;
    int samp_k_;
    float temp_;
    float top_p_;
    std::string mkCtx(const std::vector<RankHit> &hits) const;
    std::string mkPrompt(const std::string &q, const std::string &ctx) const;
    static void putTok(llama_batch &b, llama_token t, llama_pos p, llama_seq_id sid, bool logit);
};
