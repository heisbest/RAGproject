#pragma once

#include "chunk.h"
#include "config.h"
#include <string>
#include <vector>

class DocumentProcessor {
public:
    explicit DocumentProcessor(const AppConfig &cfg);
    std::vector<Chunk> processNovel(const std::string &path);

private:
    int sz_, ov_;
    uint64_t nid_ = 0;
    static size_t nextUtf8(const std::string &t, size_t p);
    static size_t prevUtf8(const std::string &t, size_t p);
    static size_t sentEnd(const std::string &t, size_t a, size_t b);
    std::vector<Chunk> cut(const std::string &t, const std::string &meta);
};
