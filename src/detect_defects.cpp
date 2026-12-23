#include "detect.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <vector>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: detect_defects <reference> <test> <output directory>\n";
        return 1;
    }

    const cv::Mat reference = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
    const cv::Mat test = cv::imread(argv[2], cv::IMREAD_GRAYSCALE);
    if (reference.empty() || test.empty()) {
        std::cerr << "Could not read image: " << (reference.empty() ? argv[1] : argv[2]) << '\n';
        return 1;
    }
    if (reference.size() != test.size()) {
        std::cerr << "Image sizes differ: " << reference.size() << " and " << test.size() << '\n';
        return 1;
    }

    const fs::path outputDirectory = argv[3];
    std::error_code error;
    fs::create_directories(outputDirectory, error);
    if (error) {
        std::cerr << "Could not create directory: " << outputDirectory << '\n';
        return 1;
    }

    const std::vector<Defect> defects = detectDefects(reference, test, DetectorSettings{});

    std::cout << "Possible defects: " << defects.size() << '\n';
    for (const Defect& defect : defects) {
        const cv::Rect& box = defect.region.box;
        std::cout << (defect.missingCopper ? "missing" : "extra  ") << "  x=" << box.x
                  << " y=" << box.y << " width=" << box.width << " height=" << box.height
                  << " pixels=" << defect.region.area << '\n';
    }

    const fs::path resultPath = outputDirectory / "result.png";
    if (!cv::imwrite(resultPath.string(), drawDefects(test, defects))) {
        std::cerr << "Could not write image: " << resultPath << '\n';
        return 1;
    }
    return 0;
}
