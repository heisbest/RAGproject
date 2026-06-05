#pragma once
#include <string>
#include <vector>
#include "llamamodel.h"

class EmbeddingEngine
{
public:
    explicit EmbeddingEngine(LlamaModelBase& model);
    std::vector<float> generateEmbedding(const std::string& text);
private:
    LlamaModelBase& model_;
    std::string sanitizeUtf8(const std::string& text);
};