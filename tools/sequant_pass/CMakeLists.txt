cmake_minimum_required(VERSION 3.28)
project(sequant_smith_opt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(SeQuant REQUIRED)
find_package(nlohmann_json REQUIRED)

add_executable(sequant_smith_opt
  src/sequant_smith_opt.cpp
)
target_include_directories(sequant_smith_opt PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(sequant_smith_opt PRIVATE
  SeQuant::core
  SeQuant::optimize
  SeQuant::mbpt
  nlohmann_json::nlohmann_json
)
target_compile_options(sequant_smith_opt PRIVATE -O3 -Wall -Wextra -Wno-sign-compare)

add_executable(mr_equation_compiler
  src/mr_equation_compiler.cpp
)
target_include_directories(mr_equation_compiler PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(mr_equation_compiler PRIVATE
  SeQuant::core
  SeQuant::optimize
  SeQuant::mbpt
  nlohmann_json::nlohmann_json
)
target_compile_options(mr_equation_compiler PRIVATE -O3 -Wall -Wextra -Wno-sign-compare)

add_executable(sequant_smith_opt_v2
  v2/main.cpp
)
target_include_directories(sequant_smith_opt_v2 PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/v2
)
target_link_libraries(sequant_smith_opt_v2 PRIVATE
  nlohmann_json::nlohmann_json
)
target_compile_options(sequant_smith_opt_v2 PRIVATE -O3 -Wall -Wextra -Wno-sign-compare)
