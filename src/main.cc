#include "config.h"
#include "mragapp.h"

#include <cstring>
#include <iostream>

static void llama_null_log(enum ggml_log_level, const char*, void*) {}

static void print_usage(const char* prog)
{
    std::cerr << "用法:\n"
              << "  " << prog << " --ingest <小说TXT路径> <输出数据库路径>\n"
              << "  " << prog << " --chat <数据库路径>\n";
}

int main(int argc, char** argv)
{
    llama_log_set(llama_null_log, nullptr);

    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }

    AppConfig config = AppConfig::load("config.json");

    try {
        MragApp app(config);

        if (std::strcmp(argv[1], "--ingest") == 0) {
            if (argc < 4) {
                print_usage(argv[0]);
                return 1;
            }
            app.buildKnowledgeBase(argv[2], argv[3]);
        } else if (std::strcmp(argv[1], "--chat") == 0) {
            if (argc < 3) {
                print_usage(argv[0]);
                return 1;
            }
            app.chatLoop(argv[2]);
        } else {
            print_usage(argv[0]);
            return 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "错误: " << e.what() << std::endl;
        return 1;
    }

    return 0;
}
