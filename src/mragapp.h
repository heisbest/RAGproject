#pragma once

#include "config.h"
#include "document.h"
#include "embeddingengine.h"
#include "generationengine.h"
#include "llamamodel.h"
#include "vectorDatabase.h"

class MragApp
{
    // 保证 llama 后端在所有模型之前初始化、最后释放
    struct BackendGuard
    {
        BackendGuard();
        ~BackendGuard();
    };

    BackendGuard guard_;
    AppConfig config_;
    LlamaModelBase emb_model_;
    LlamaModelBase gen_model_;
    EmbeddingEngine emb_engine_;
    GenerationEngine gen_engine_;

public:
    explicit MragApp(const AppConfig& config);
    void buildKnowledgeBase(const std::string& txt, const std::string& db);
    void chatLoop(const std::string& db);
};
