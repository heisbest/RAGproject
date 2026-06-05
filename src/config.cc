#include "config.h"
#include <fstream>
#include <nlohmann/json.hpp>
using json = nlohmann::json;

AppConfig AppConfig::load(const std::string& path)
{
    AppConfig cfg;
    std::ifstream fin(path);
    if(!fin)return cfg;
    json j;
    fin>>j;
    auto models=j.value("models", json::object());
    cfg.emb_model_path=models.value("embedding",cfg.emb_model_path);
    cfg.gen_model_path=models.value("generation",cfg.gen_model_path);
    cfg.n_gpu_layers=models.value("n_gpu_layers",cfg.n_gpu_layers);
    return cfg;
}