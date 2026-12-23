cmake_minimum_required(VERSION 3.16)
project(DieDiff LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_compile_options(-Wall -Wextra)

option(DIEDIFF_SANITIZE "Build with AddressSanitizer and UBSan" OFF)
if(DIEDIFF_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs highgui)

add_executable(image_info src/image_info.cpp)
target_link_libraries(image_info PRIVATE ${OpenCV_LIBS})

enable_testing()
add_executable(test_mat_basics tests/test_mat_basics.cpp)
target_link_libraries(test_mat_basics PRIVATE ${OpenCV_LIBS})
add_test(NAME mat_basics COMMAND test_mat_basics)
