#include "align.hpp"
#include "compare.hpp"
#include "detect.hpp"

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

// Runs work, stores its duration in milliseconds and returns its result.
template <typename Work>
auto timed(std::vector<double>& times, Work work) {
    const auto start = std::chrono::steady_clock::now();
    auto result = work();
    const auto end = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    return result;
}

void print(const std::string& name, std::vector<double> times) {
    std::sort(times.begin(), times.end());
    std::cout << std::left << std::setw(24) << name << std::right << std::fixed
              << std::setprecision(2) << std::setw(10) << times[times.size() / 2] << std::setw(10)
              << times[times.size() * 95 / 100] << '\n';
}

void benchmark(const fs::path& root, const std::string& splitName, int boardLimit) {
    std::ifstream split(root / splitName);
    if (!split) {
        throw std::runtime_error("Could not read split file: " + (root / splitName).string());
    }

    // Images are loaded first so that disk access is not part of the timing.
    std::vector<std::pair<cv::Mat, cv::Mat>> boards;
    std::string imageName;
    std::string labelName;
    while (static_cast<int>(boards.size()) < boardLimit && split >> imageName >> labelName) {
        const std::string base = (root / imageName).replace_extension().string();
        boards.emplace_back(cv::imread(base + "_temp.jpg", cv::IMREAD_GRAYSCALE),
                            cv::imread(base + "_test.jpg", cv::IMREAD_GRAYSCALE));
        if (boards.back().first.empty() || boards.back().second.empty()) {
            throw std::runtime_error("Could not read board: " + base);
        }
    }
    if (boards.empty()) {
        throw std::runtime_error("No boards to measure");
    }

    const DetectorSettings settings;
    detectDefects(boards[0].first, boards[0].second, settings);  // warm-up, not measured

    std::vector<double> shift, tiles, difference, median, threshold, opening, regions, total;
    for (const auto& [reference, test] : boards) {
        const cv::Point start = timed(shift, [&] { return findShift(reference, test); });
        const cv::Mat aligned = timed(tiles, [&] {
            return alignTiles(reference, test, start, settings.tileSize, settings.searchRange);
        });
        const cv::Mat changed = timed(difference, [&] { return missingCopper(aligned, test); });
        const cv::Mat filtered = timed(median, [&] {
            cv::Mat result;
            cv::medianBlur(changed, result, settings.medianSize);
            return result;
        });
        const cv::Mat mask =
            timed(threshold, [&] { return applyThreshold(filtered, settings.threshold); });
        const cv::Mat cleaned =
            timed(opening, [&] { return removeThinRegions(mask, settings.openingSize); });
        timed(regions, [&] {
            return growAndMerge(findRegions(cleaned, settings.minArea), settings.boxMargin,
                                test.size());
        });
        timed(total, [&] { return detectDefects(reference, test, settings); });
    }

    std::cout << "Boards: " << boards.size() << ", one thread, milliseconds per call\n"
              << "Stages marked * run twice per board\n\n"
              << std::left << std::setw(24) << "Stage" << std::right << std::setw(10) << "median"
              << std::setw(10) << "95%" << '\n';
    print("Whole-image shift", shift);
    print("Tile search", tiles);
    print("Difference *", difference);
    print("Median filter *", median);
    print("Threshold *", threshold);
    print("Opening *", opening);
    print("Regions and boxes *", regions);
    print("Complete detector", total);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: benchmark <PCBData directory> <split file> <number of boards>\n";
        return 1;
    }
    try {
        cv::setNumThreads(1);
        benchmark(argv[1], argv[2], std::stoi(argv[3]));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
