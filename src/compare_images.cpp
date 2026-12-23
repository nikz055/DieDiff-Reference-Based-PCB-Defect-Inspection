#include "compare.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <filesystem>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

bool saveImage(const fs::path& path, const cv::Mat& image) {
    if (!cv::imwrite(path.string(), image)) {
        std::cerr << "Could not write image: " << path << '\n';
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: compare_images <reference> <test> <output directory>\n";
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

    const cv::Mat difference = absoluteDifference(reference, test);
    const cv::Mat missing = missingCopper(reference, test);
    const cv::Mat extra = extraCopper(reference, test);

    // Changes above half the grey range, which ignores faint JPEG noise.
    const int strongChange = 128;
    std::cout << "Pixels with any change:    " << cv::countNonZero(difference) << " of "
              << difference.total() << '\n'
              << "Pixels with strong change: " << cv::countNonZero(difference > strongChange) << '\n'
              << "  missing copper:          " << cv::countNonZero(missing > strongChange) << '\n'
              << "  extra copper:            " << cv::countNonZero(extra > strongChange) << '\n';

    const bool saved = saveImage(outputDirectory / "difference.png", difference) &&
                       saveImage(outputDirectory / "polarity.png", drawPolarity(missing, extra));
    return saved ? 0 : 1;
}
