cmake_minimum_required(VERSION 3.10)
project(InventoryStitcher)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Encuentra OpenCV
find_package(OpenCV 4 REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

# Encuentra pybind11
find_package(pybind11 REQUIRED)

# Crea el módulo de Python en lugar de un ejecutable
pybind11_add_module(stitcher_cpp src/stitcher_cpp.cpp)

# Enlaza las librerías necesarias
target_link_libraries(stitcher_cpp PRIVATE ${OpenCV_LIBS})

message(STATUS "OpenCV libraries: ${OpenCV_LIBS}")
message(STATUS "Configuración completada para el módulo de Python.")