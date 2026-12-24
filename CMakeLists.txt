cmake_minimum_required(VERSION 3.18)
project(rigidarm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(PYBIND11_FINDPYTHON ON)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_core cpp/bindings.cpp cpp/dynamics.cpp cpp/integrators.cpp)
if(MSVC)
  target_compile_options(_core PRIVATE /W4)
else()
  target_compile_options(_core PRIVATE -Wall -Wextra)
endif()
install(TARGETS _core DESTINATION rigidarm)
