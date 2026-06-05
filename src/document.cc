#include "document.h"
#include <regex>
#include <fstream>
#include <stdexcept>
#ifdef _WIN32
#include <windows.h>
#endif
#include <iostream>
#include <algorithm>
#include <cctype>
//函数零：定义构造函数
DocumentProcessor::DocumentProcessor(const AppConfig& config): config_(config)
{
}
//函数一：判断是不是标题
bool DocumentProcessor::isChapterTitle(const std::string& line) const
{
    static const std::regex pattern(R"(^\s*第[一二三四五六七八九十百千万零〇两0-9]+[章节回卷篇部集].*)");
    return std::regex_search(line, pattern);
}
//函数二：找到下一个编码边界防止切断字符
size_t DocumentProcessor::nextUtf8Boundary(const std::string& text,size_t targetpos) const
{
    if(targetpos==0)
    {
        return 0;
    }
    if(targetpos>=text.size()){
        return text.size()-1;
    }
    while(targetpos>0 && (static_cast<unsigned char>(text[targetpos]) & 0xC0) == 0x80)
    {
        targetpos--;
    }
    return targetpos;
}
//函数三：寻找上一个编码边界在后续overlap中使用，防止切断字符
size_t DocumentProcessor::prevUtf8Boundary(const std::string& text,size_t targetpos) const
{
    if(targetpos>=text.size())
    {
        targetpos=text.size()-1;
    }
    while(targetpos<text.size() && (static_cast<unsigned char>(text[targetpos]) & 0xC0) == 0x80)
    {
        targetpos++;
    }
    return targetpos;
}
//函数四：去掉讨厌的换行符
std::string DocumentProcessor::normalizeLine(const std::string& line) const
{
    std::string result = line;

    if (!result.empty() &&
        result.back() == '\r')
    {
        result.pop_back();
    }
    return result;
}
//函数五：寻找最佳切分点
size_t DocumentProcessor::findSentenceBoundary(const std::string& text,size_t pos) const
{
    if(pos >= text.size())
    {
        return text.size();
    }
    const size_t search_window = 100;
    size_t start = (pos > search_window)? pos - search_window: 0;
    const std::vector<std::string> marks ={"。","！","？",".","!","?"};
    size_t best = std::string::npos;
    std::string best_mark;
    for(const auto& mark : marks)
    {
        size_t p = text.rfind(mark, pos);
        if(p != std::string::npos && p >= start && (best == std::string::npos || p > best))
        {
            best = p;
            best_mark = mark;
        }
    }
    if(best != std::string::npos)
    {
        return best + best_mark.size();
    }
    size_t forward_end = std::min(text.size(), pos + search_window);
    size_t best_fwd = std::string::npos;
    std::string best_fwd_mark;
    for(const auto& mark : marks)
    {
        size_t p = text.find(mark, pos);
        if(p != std::string::npos && p < forward_end && (best_fwd == std::string::npos || p < best_fwd))
        {
            best_fwd = p;
            best_fwd_mark = mark;
        }
    }
    if(best_fwd != std::string::npos)
    {
        return best_fwd + best_fwd_mark.size();
    }
    while(pos > 0 && (static_cast<unsigned char>(text[pos]) & 0xC0) == 0x80)
    {
        pos--;
    }
    return pos;
}
//函数六：核心函数，处理小说文本，返回切好的chunk
std::vector<Chunk> DocumentProcessor::processNovel(const std::string& filepath)
{
    std::ifstream in(filepath);
    std::vector<Chunk> chunks;
    std::string line;
    std::string current_chapter="unknown";
    std::string buffer;
    size_t chunk_id=0;;
    if(!in)
    {
        throw std::runtime_error("无法打开这个文件: " + filepath);
    }
    while(std::getline(in,line))
    {
        line=normalizeLine(line);
        if(isChapterTitle(line))
        {
            current_chapter=line;
            continue;
        }
        if(line.empty())
        {
            continue;
        }
        buffer+=line+"\n";
        while(buffer.size()>=config_.chunk_size)
        {
            const std::vector<std::string> puncts = {"。","！","？",".","!","?"};
            size_t trim_start = 0;
            while(trim_start < buffer.size())
            {
                if(std::isspace(static_cast<unsigned char>(buffer[trim_start])))
                {
                    trim_start++;
                    continue;
                }
                bool is_punct = false;
                for(const auto &p : puncts)
                {
                    if(buffer.compare(trim_start, p.size(), p) == 0)
                    {
                        is_punct = true;
                        trim_start += p.size();
                        break;
                    }
                }
                if(!is_punct)
                {
                    break;
                }
            }
            if(trim_start > 0)
            {
                buffer = buffer.substr(trim_start);
            }
            size_t split_pos=findSentenceBoundary(buffer,config_.chunk_size);
            if(split_pos==0)
            {
                break;
            }
            std::string chunk_text=buffer.substr(0,split_pos);
            std::replace(chunk_text.begin(), chunk_text.end(), '\n', ' ');
            while(!chunk_text.empty() && std::isspace(static_cast<unsigned char>(chunk_text.back())))
            {
                chunk_text.pop_back();
            }
            const std::vector<std::string> marks = {"。","！","？",".","!","?"};
            auto ends_with_punct = [&](const std::string& text)->bool{
                if(text.empty())
                {
                    return false;
                }
                char last = text.back();
                if(last == '.' || last == '!' || last == '?')
                {
                    return true;
                }
                if(text.size() >= 3)
                {
                    std::string tail = text.substr(text.size() - 3);
                    return tail == "。" || tail == "！" || tail == "？";
                }
                return false;
            };
            if(!ends_with_punct(chunk_text))
            {
                size_t extend_pos = std::string::npos;
                for(const auto &p: marks)
                {
                    size_t ppos = buffer.find(p, split_pos);
                    if(ppos!=std::string::npos && (extend_pos==std::string::npos || ppos < extend_pos))
                    {
                        extend_pos = ppos + p.size();
                    }
                }
                if(extend_pos!=std::string::npos)
                {
                    split_pos = extend_pos;
                    chunk_text = buffer.substr(0,split_pos);
                    std::replace(chunk_text.begin(), chunk_text.end(), '\n', ' ');
                    while(!chunk_text.empty() && std::isspace(static_cast<unsigned char>(chunk_text.back())))
                    {
                        chunk_text.pop_back();
                    }
                }
            }
            Chunk chunk;
            chunk.id=chunk_id++;
            chunk.text=chunk_text;
            chunk.metadata=current_chapter;
            chunks.push_back(std::move(chunk));
                size_t overlap_begin=(split_pos>config_.overlap_size)?split_pos-config_.overlap_size:0;
                size_t adjusted = std::string::npos;
                size_t backward_limit = (split_pos > (config_.overlap_size + 200)) ? split_pos - (config_.overlap_size + 200) : 0;
                for(const auto &p: puncts)
                {
                    if(split_pos==0) continue;
                    size_t search_pos = (split_pos>0)?split_pos-1:std::string::npos;
                    size_t ppos = buffer.rfind(p, search_pos);
                    if(ppos!=std::string::npos && ppos >= backward_limit)
                    {
                        adjusted = ppos + p.size();
                        break;
                    }
                }
                if(adjusted==std::string::npos)
                {
                    for(const auto &p: puncts)
                    {
                        size_t ppos = buffer.find(p, overlap_begin);
                        if(ppos!=std::string::npos && ppos < split_pos)
                        {
                            adjusted = ppos + p.size();
                            break;
                        }
                    }
                }
                if(adjusted==std::string::npos)
                {
                    if(split_pos>0)
                    {
                        size_t nl = buffer.rfind('\n', split_pos-1);
                        if(nl!=std::string::npos && nl >= backward_limit)
                        {
                            adjusted = nl + 1;
                        }
                    }
                }
                if(adjusted==std::string::npos)
                {
                    size_t nl = buffer.find('\n', overlap_begin);
                    if(nl!=std::string::npos && nl < split_pos)
                    {
                        adjusted = nl + 1;
                    }
                }
                if(adjusted!=std::string::npos && adjusted < split_pos)
                {
                    overlap_begin = adjusted;
                }
                overlap_begin=nextUtf8Boundary(buffer,overlap_begin);
                buffer=buffer.substr(overlap_begin);
            if(chunk_text.empty()){
                break;
            }
        }
    }
    if(!buffer.empty())
    {
        const std::vector<std::string> puncts = {"。","！","？",".","!","?"};
        size_t trim_start = 0;
        while(trim_start < buffer.size())
        {
            if(std::isspace(static_cast<unsigned char>(buffer[trim_start])))
            {
                trim_start++;
                continue;
            }
            bool is_punct = false;
            for(const auto &p : puncts)
            {
                if(buffer.compare(trim_start, p.size(), p) == 0)
                {
                    is_punct = true;
                    trim_start += p.size();
                    break;
                }
            }
            if(!is_punct)
            {
                break;
            }
        }
        if(trim_start > 0)
        {
            buffer = buffer.substr(trim_start);
        }
        std::string chunk_text = buffer;
        std::replace(chunk_text.begin(), chunk_text.end(), '\n', ' ');
        while(!chunk_text.empty() && std::isspace(static_cast<unsigned char>(chunk_text.back())))
        {
            chunk_text.pop_back();
        }
        Chunk chunk;
        chunk.id=chunk_id++;
        chunk.text=chunk_text;
        chunk.metadata=current_chapter;
        chunks.push_back(std::move(chunk));
    }
    return chunks;
}
// int main()
// {
// #ifdef _WIN32
//     SetConsoleOutputCP(CP_UTF8);
//     SetConsoleCP(CP_UTF8);
// #endif
//     std::cout << "你好世界" << std::endl;
//     AppConfig config;
//     DocumentProcessor processor(config);

//     auto chunks = processor.processNovel("king3.txt");

//     for (const auto& chunk : chunks)
//     {
//         std::cout << "ID: " << chunk.id << "\n";
//         std::cout << "Chapter: " << chunk.metadata << "\n";
//         std::cout << chunk.text << "\n";
//         std::cout << "------------------\n";
//     }

//     return 0;
// }