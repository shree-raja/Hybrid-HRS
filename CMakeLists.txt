cmake_minimum_required(VERSION 3.16)
project(hrs LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(LGBM_ROOT "/tmp/lightgbm-install" CACHE PATH "Prefix where LightGBM was installed")

add_library(hrs_core
  src/hazard.cpp
  src/learner.cpp
  src/caches.cpp
  src/trace.cpp
)
target_include_directories(hrs_core PUBLIC ${CMAKE_SOURCE_DIR}/include ${LGBM_ROOT}/include)
target_link_libraries(hrs_core PUBLIC ${LGBM_ROOT}/lib/lib_lightgbm.a pthread)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(hrs_core PUBLIC OpenMP::OpenMP_CXX)
endif()
target_compile_options(hrs_core PRIVATE -O3 -Wall -Wextra -Wno-unused-parameter)

add_executable(hrs_sim src/main.cpp)
target_link_libraries(hrs_sim PRIVATE hrs_core)

add_executable(hrs_selftest src/self_test.cpp)
target_link_libraries(hrs_selftest PRIVATE hrs_core)

install(TARGETS hrs_sim hrs_selftest RUNTIME DESTINATION bin)
