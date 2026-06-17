#pragma once

#include "chunk.h"
#include <string>
#include <vector>

struct RankHit {
    float score;
    Chunk chunk;
};

class VectorDatabase {
public:
    void insert(const Chunk &c);
    void insert(const std::vector<Chunk> &list);
    std::vector<RankHit> search(const std::vector<float> &q, int k, float min_score) const;
    bool saveToDisk(const std::string &path) const;
    bool loadFromDisk(const std::string &path);
    size_t size() const { return data_.size(); }

private:
    static constexpr uint32_t MAGIC = 0x4D524147;
    static constexpr uint32_t VER = 1;
    std::vector<Chunk> data_;
    static float cosSim(const std::vector<float> &a, const std::vector<float> &b);
};
