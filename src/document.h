#pragma once
#include <string>
#include <vector>
#include "chunk.h"
#include "config.h"
class DocumentProcessor
{
public:
    explicit DocumentProcessor(const AppConfig& config);
    std::vector<Chunk> processNovel(const std::string& filepath);
private:
    AppConfig config_;
    bool isChapterTitle(const std::string& line) const;
    std::string normalizeLine(const std::string& line) const;
    size_t findSentenceBoundary(const std::string& text,size_t target) const;
    size_t nextUtf8Boundary(const std::string& text,size_t pos) const;
    size_t prevUtf8Boundary(const std::string& text,size_t pos) const;
};