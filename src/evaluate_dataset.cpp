#include "detect.hpp"
#include "evaluate.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <array>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

const double minIou = 0.33;  // the overlap rule used by the DeepPCB benchmark
const std::array<const char*, 7> typeNames = {"",     "open",            "short",   "mousebite",
                                              "spur", "spurious copper", "pin-hole"};

cv::Mat loadImage(const fs::path& path) {
    const cv::Mat image = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
    if (image.empty()) {
        throw std::runtime_error("Could not read image: " + path.string());
    }
    return image;
}

Alignment parseAlignment(const std::string& name) {
    if (name == "none") {
        return Alignment::None;
    }
    if (name == "whole") {
        return Alignment::WholeImage;
    }
    if (name == "tiles") {
        return Alignment::Tiles;
    }
    throw std::runtime_error("Unknown alignment: " + name);
}

void evaluate(const fs::path& root, const std::string& splitName, const DetectorSettings& settings,
              const std::string& csvPath) {
    std::ifstream split(root / splitName);
    if (!split) {
        throw std::runtime_error("Could not read split file: " + (root / splitName).string());
    }
    std::ofstream csv;
    if (!csvPath.empty()) {
        csv.open(csvPath);
        if (!csv) {
            throw std::runtime_error("Could not write file: " + csvPath);
        }
        csv << "image,true_positives,false_positives,false_negatives\n";
    }

    Counts total;
    std::array<int, 7> labelled{};
    std::array<int, 7> found{};
    double iouSum = 0.0;
    int boards = 0;

    std::string imageName;
    std::string labelName;
    while (split >> imageName >> labelName) {
        // The split lists "x.jpg"; the files are "x_temp.jpg" and "x_test.jpg".
        const std::string base = (root / imageName).replace_extension().string();
        const cv::Mat reference = loadImage(base + "_temp.jpg");
        const cv::Mat test = loadImage(base + "_test.jpg");
        const std::vector<Label> labels = loadLabels((root / labelName).string());

        std::vector<cv::Rect> boxes;
        for (const Defect& defect : detectDefects(reference, test, settings)) {
            boxes.push_back(defect.region.box);
        }

        const std::vector<int> matches = matchDetections(boxes, labels, minIou);
        Counts counts;
        for (std::size_t i = 0; i < labels.size(); ++i) {
            ++labelled[labels[i].type];
            if (matches[i] >= 0) {
                ++counts.truePositives;
                ++found[labels[i].type];
                iouSum += intersectionOverUnion(boxes[matches[i]], labels[i].box);
            }
        }
        counts.falsePositives = static_cast<int>(boxes.size()) - counts.truePositives;
        counts.falseNegatives = static_cast<int>(labels.size()) - counts.truePositives;

        total.truePositives += counts.truePositives;
        total.falsePositives += counts.falsePositives;
        total.falseNegatives += counts.falseNegatives;
        ++boards;
        if (csv.is_open()) {
            csv << imageName << ',' << counts.truePositives << ',' << counts.falsePositives << ','
                << counts.falseNegatives << '\n';
        }
    }
    if (boards == 0) {
        throw std::runtime_error("The split file lists no images");
    }

    std::cout << std::fixed << std::setprecision(4) << "Boards:          " << boards << '\n'
              << "True positives:  " << total.truePositives << '\n'
              << "False positives: " << total.falsePositives << '\n'
              << "False negatives: " << total.falseNegatives << '\n'
              << "Precision:       " << precision(total) << '\n'
              << "Recall:          " << recall(total) << '\n'
              << "F1:              " << f1Score(total) << '\n';
    if (total.truePositives > 0) {
        std::cout << "Mean IoU of matches: " << iouSum / total.truePositives << '\n';
    }
    std::cout << "\nRecall by defect type\n";
    for (std::size_t type = 1; type < typeNames.size(); ++type) {
        const Counts counts{found[type], 0, labelled[type] - found[type]};
        std::cout << "  " << std::left << std::setw(16) << typeNames[type] << std::right
                  << recall(counts) << "  (" << found[type] << " of " << labelled[type] << ")\n";
    }
}

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::cerr << "Usage: evaluate_dataset <PCBData directory> <split file> <none|whole|tiles> "
                     "[per-board csv]\n";
        return 1;
    }
    try {
        evaluate(argv[1], argv[2], tunedSettings(parseAlignment(argv[3])), argc == 5 ? argv[4] : "");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
