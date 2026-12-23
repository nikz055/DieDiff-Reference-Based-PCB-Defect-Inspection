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

find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc highgui)
find_package(Threads REQUIRED)

add_library(compare STATIC src/compare.cpp)
target_include_directories(compare PUBLIC src)
target_link_libraries(compare PUBLIC ${OpenCV_LIBS})

add_library(align STATIC src/align.cpp)
target_include_directories(align PUBLIC src)
target_link_libraries(align PUBLIC ${OpenCV_LIBS})

add_library(detect STATIC src/detect.cpp)
target_include_directories(detect PUBLIC src)
target_link_libraries(detect PUBLIC align compare)

add_library(evaluate STATIC src/evaluate.cpp)
target_include_directories(evaluate PUBLIC src)
target_link_libraries(evaluate PUBLIC ${OpenCV_LIBS})

add_executable(image_info src/image_info.cpp)
target_link_libraries(image_info PRIVATE ${OpenCV_LIBS})

add_executable(compare_images src/compare_images.cpp)
target_link_libraries(compare_images PRIVATE compare)

add_executable(detect_defects src/detect_defects.cpp)
target_link_libraries(detect_defects PRIVATE detect)

add_executable(make_demo_board src/make_demo_board.cpp)
target_link_libraries(make_demo_board PRIVATE ${OpenCV_LIBS})

add_executable(evaluate_dataset src/evaluate_dataset.cpp)
target_link_libraries(evaluate_dataset PRIVATE detect evaluate Threads::Threads)

add_executable(benchmark src/benchmark.cpp)
target_link_libraries(benchmark PRIVATE align compare detect)

enable_testing()
add_executable(test_mat_basics tests/test_mat_basics.cpp)
target_link_libraries(test_mat_basics PRIVATE ${OpenCV_LIBS})
add_test(NAME mat_basics COMMAND test_mat_basics)

add_executable(test_compare tests/test_compare.cpp)
target_link_libraries(test_compare PRIVATE compare)
add_test(NAME compare COMMAND test_compare)

add_executable(test_align tests/test_align.cpp)
target_link_libraries(test_align PRIVATE align)
add_test(NAME align COMMAND test_align)

add_executable(test_detect tests/test_detect.cpp)
target_link_libraries(test_detect PRIVATE detect)
add_test(NAME detect COMMAND test_detect)

add_executable(test_evaluate tests/test_evaluate.cpp)
target_link_libraries(test_evaluate PRIVATE evaluate)
add_test(NAME evaluate COMMAND test_evaluate)
