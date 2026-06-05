#include "vectorDatabase.h"
#include "chunk.cc"
#include <fstream>
#include <stdexcept>    
#include <algorithm>
#include <cmath>
#include <queue>
#include <iostream>
//函数一：添加数据块
void VectorDatabase::addChunk(const Chunk& chunk)
{
    chunks_.push_back(chunk);
}
//函数二：计算余弦相似度
float VectorDatabase::cosineSimilarity(const std::vector<float>& a,const std::vector<float>& b) const
{
    if(a.size()!=b.size())
    {
        throw std::invalid_argument("向量维度不相等");
    }
    float dot=0.0f;
    float moa=0.0f;
    float mob=0.0f;
    for(size_t i=0;i<a.size();++i)
    {
        dot+=a[i]*b[i];
        moa+=a[i]*a[i];
        mob+=b[i]*b[i];
    }
    if(moa==0.0f || mob==0.0f)
    {
        return 0.0f;
    }
    return dot/(std::sqrt(moa)*std::sqrt(mob));
}
//函数三：使用最小堆实现 O(n log k) 检索
std::vector<Chunk> VectorDatabase::search(const std::vector<float>& query_embedding, size_t top_k) const
{
    if(chunks_.empty())
    {
        return {};
    }
    if(top_k == 0)
    {
        return {};
    }
    
    size_t normal_size = chunks_[0].embedding.size();
    if(query_embedding.size() != normal_size)
    {
        throw std::invalid_argument("查询嵌入维度与数据库中不匹配");
    }

    // 使用最小堆维护 top_k 个最相似的块
    // 比较器：保持最小值在堆顶，用于维护 top_k 最大值
    auto cmp = [](const std::pair<float, const Chunk*>& a, const std::pair<float, const Chunk*>& b) {
        return a.first > b.first;  // 最小堆（小的值优先级高）
    };
    
    std::priority_queue<std::pair<float, const Chunk*>, std::vector<std::pair<float, const Chunk*>>, decltype(cmp)> min_heap(cmp);

    for(const auto& chunk : chunks_)
    {
        float score = cosineSimilarity(query_embedding, chunk.embedding);
        
        if(min_heap.size() < top_k)
        {
            // 堆未满，直接添加
            min_heap.push({score, &chunk});
        }
        else if(score > min_heap.top().first)
        {
            // 当前分数大于堆中最小值，替换堆顶
            min_heap.pop();
            min_heap.push({score, &chunk});
        }
    }

    // 从堆中提取结果
    std::vector<Chunk> results;
    while(!min_heap.empty())
    {
        results.push_back(*min_heap.top().second);
        min_heap.pop();
    }
    
    // 反转以获得从高到低排序的结果
    std::reverse(results.begin(), results.end());
    return results;
}
//函数五：保存数据到磁盘（含文件头校验）
void VectorDatabase::saveToDisk(const std::string& filename) const
{
    std::ofstream out(filename, std::ios::binary);
    if(!out)
    {
        throw std::runtime_error("无法打开文件进行写入: " + filename);
    }

    // 写入文件头：魔数和版本号
    uint32_t magic = MAGIC_NUMBER;
    uint32_t version = VERSION;
    
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));

    // 写入数据块数量
    uint64_t count = chunks_.size();
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));

    // 写入所有数据块
    for(const auto& chunk : chunks_)
    {
        chunk.serialize(out);
    }

    out.close();
}
//函数六：从二进制文件加载数据（含文件头校验）
bool VectorDatabase::loadFromDisk(const std::string& filename)
{
    std::ifstream in(filename, std::ios::binary);
    if(!in)
    {
        std::cerr << "错误：无法打开文件进行读取: " << filename << std::endl;
        return false;
    }

    // 读取并校验文件头
    uint32_t magic = 0;
    uint32_t version = 0;
    
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if(!in)
    {
        std::cerr << "错误：无法读取魔数" << std::endl;
        return false;
    }

    if(magic != MAGIC_NUMBER)
    {
        std::cerr << "错误：文件魔数不匹配。期望: 0x" << std::hex << MAGIC_NUMBER 
                  << "，实际: 0x" << magic << std::dec << std::endl;
        return false;
    }

    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    if(!in)
    {
        std::cerr << "错误：无法读取版本号" << std::endl;
        return false;
    }

    if(version != VERSION)
    {
        std::cerr << "错误：文件版本不匹配。期望: " << VERSION 
                  << "，实际: " << version << std::endl;
        return false;
    }

    // 读取数据块数量
    uint64_t count = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    if(!in)
    {
        std::cerr << "错误：无法读取数据块数量" << std::endl;
        return false;
    }

    // 清空现有数据并读取新数据
    chunks_.clear();
    chunks_.reserve(count);

    for(uint64_t i = 0; i < count; ++i)
    {
        try
        {
            Chunk chunk = Chunk::deserialize(in);
            chunks_.push_back(std::move(chunk));
        }
        catch(const std::exception& e)
        {
            std::cerr << "错误：反序列化第 " << i << " 个数据块失败: " << e.what() << std::endl;
            return false;
        }
    }

    in.close();
    return true;
}