cmake_minimum_required(VERSION 3.22.1)
project(edge_asr_jni LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(edge_asr_jni SHARED jni_audio_bridge.cpp)

# Reuse the exact same lock-free C++20 SPSC ring buffer header as macOS/Linux CLI.
target_include_directories(edge_asr_jni PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../../../../native/include
)

target_compile_options(edge_asr_jni PRIVATE -Wall -Wextra -O2)

# Mandatory Google Play 16 KB page-size alignment for Android 15+ (NDK r27+).
target_link_options(edge_asr_jni PRIVATE
    "-Wl,-z,max-page-size=16384"
    "-Wl,-z,common-page-size=16384"
)

find_library(log-lib log)
target_link_libraries(edge_asr_jni PRIVATE ${log-lib})
