cmake_minimum_required(VERSION 3.18)
project(edge_asr_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(edge_asr_core INTERFACE)
target_include_directories(edge_asr_core INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(MSVC)
    target_compile_options(edge_asr_core INTERFACE /W4)
else()
    target_compile_options(edge_asr_core INTERFACE -Wall -Wextra -Wpedantic)
endif()

add_executable(edge_asr_cli src/edge_asr_cli.cpp)
target_link_libraries(edge_asr_cli PRIVATE edge_asr_core)

add_library(edge_asr_capi SHARED src/c_api.cpp)
target_link_libraries(edge_asr_capi PRIVATE edge_asr_core)
set_target_properties(edge_asr_capi PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN YES
)

if(ANDROID)
    # Mandatory Google Play 16 KB page-size alignment for Android 15+ (NDK r27+).
    foreach(tgt edge_asr_cli edge_asr_capi)
        target_link_options(${tgt} PRIVATE
            "-Wl,-z,max-page-size=16384"
            "-Wl,-z,common-page-size=16384"
        )
    endforeach()
endif()
