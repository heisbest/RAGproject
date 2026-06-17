#pragma once

#include "config.h"
#include "document.h"
#include "embeddingengine.h"
#include "generationengine.h"
#include "vectorDatabase.h"
#include "llama.h"
#include <string>

class MragApp {
public:
    MragApp(AppConfig cfg, std::string cfg_path);
    void buildKnowledgeBase(const std::string &txt, const std::string &db);
    void chatLoop(const std::string &db);

private:
    struct BackendGuard {
        BackendGuard() { llama_backend_init(); }
        ~BackendGuard() { llama_backend_free(); }
    };
    BackendGuard guard_;
    AppConfig cfg_;
    std::string cfg_path_;
    EmbeddingEngine emb_;
    GenerationEngine gen_;
    static void showHits(const std::vector<RankHit> &hits);
};
