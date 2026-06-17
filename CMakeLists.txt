cmake_minimum_required(VERSION 3.16)
project(mrag LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 优先使用本地 llama.cpp 子目录；若不存在则通过 FetchContent 拉取
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/CMakeLists.txt")
    set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    add_subdirectory(llama.cpp)
else()
    include(FetchContent)
    FetchContent_Declare(
        llama.cpp
        GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
        GIT_SHALLOW TRUE
    )
    set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(llama.cpp)
endif()

add_executable(mrag
    src/main.cc
    src/config.cc
    src/chunk.cc
    src/document.cc
    src/vectorDatabase.cc
    src/llamamodel.cc
    src/embeddingengine.cc
    src/generationengine.cc
    src/mragapp.cc
)

target_include_directories(mrag PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/include
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/ggml/include
    ${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/vendor
)

target_link_libraries(mrag PRIVATE llama ggml)

if(UNIX AND NOT APPLE)
    target_link_libraries(mrag PRIVATE pthread)
endif()
