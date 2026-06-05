#pragma once
#include <vector>
#include <string>
#include "chunk.h"

class VectorDatabase
{
public:
    void addChunk(const Chunk& chunk);
    std::vector<Chunk> search(const std::vector<float>& query_embedding, size_t top_k) const;
    void saveToDisk(const std::string& filename) const;
    bool loadFromDisk(const std::string& filename);

private:
    std::vector<Chunk> chunks_;
    float cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) const;
    
    // 文件格式常量
    static constexpr uint32_t MAGIC_NUMBER = 0x4D524147;  // "MRAG"
    static constexpr uint32_t VERSION = 1;
};