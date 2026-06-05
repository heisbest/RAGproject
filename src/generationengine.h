#pragma once
#include <string>
#include <vector>
#include "llamamodel.h"
#include "chunk.h"

class GenerationEngine
{
public:
    explicit GenerationEngine(LlamaModelBase& model);
    std::string generateStream(const std::string& query, const std::vector<Chunk>& chunks);
private:
    LlamaModelBase& model_;
};