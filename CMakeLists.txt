cmake_minimum_required(VERSION 3.16)
project(autofocus LANGUAGES CXX)

add_library(af_core STATIC af-core/af_core.cpp)
target_include_directories(af_core PUBLIC af-core)
target_compile_features(af_core PUBLIC cxx_std_17)
set_target_properties(af_core PROPERTIES CXX_EXTENSIONS OFF)

add_executable(af_runtime af-runtime/main.cpp af-runtime/config.cpp)
target_link_libraries(af_runtime PRIVATE af_core)
install(TARGETS af_runtime RUNTIME DESTINATION bin)
