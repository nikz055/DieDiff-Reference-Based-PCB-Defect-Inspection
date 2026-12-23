#include "detect.hpp"
#include "evaluate.hpp"

#include <opencv2/core.hpp>
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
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

struct Board {
    std::string imageName;
    std::string labelName;
};

struct BoardResult {
    Counts counts;
    std::array<int, 7> labelled{};
    std::array<int, 7> found{};
    double iouSum = 0.0;
};

std::vector<Board> loadSplit(const fs::path& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Could not read split file: " + path.string());
    }
    std::vector<Board> boards;
    Board board;
    while (file >> board.imageName >> board.labelName) {
        boards.push_back(board);
    }
    if (boards.empty()) {
        throw std::runtime_error("The split file lists no images");
    }
    return boards;
}

BoardResult evaluateBoard(const fs::path& root, const Board& board,
                          const DetectorSettings& settings) {
    // The split lists "x.jpg"; the files are "x_temp.jpg" and "x_test.jpg".
    const std::string base = (root / board.imageName).replace_extension().string();
    const cv::Mat reference = loadImage(base + "_temp.jpg");
    const cv::Mat test = loadImage(base + "_test.jpg");
    const std::vector<Label> labels = loadLabels((root / board.labelName).string());

    std::vector<cv::Rect> boxes;
    for (const Defect& defect : detectDefects(reference, test, settings)) {
        boxes.push_back(defect.region.box);
    }

    BoardResult result;
    const std::vector<int> matches = matchDetections(boxes, labels, minIou);
    for (std::size_t i = 0; i < labels.size(); ++i) {
        ++result.labelled[labels[i].type];
        if (matches[i] >= 0) {
            ++result.counts.truePositives;
            ++result.found[labels[i].type];
            result.iouSum += intersectionOverUnion(boxes[matches[i]], labels[i].box);
        }
    }
    result.counts.falsePositives = static_cast<int>(boxes.size()) - result.counts.truePositives;
    result.counts.falseNegatives = static_cast<int>(labels.size()) - result.counts.truePositives;
    return result;
}

std::vector<BoardResult> evaluateBoards(const fs::path& root, const std::vector<Board>& boards,
                                        const DetectorSettings& settings, int threadCount) {
    // Workers share only the counter. Each result has its own place in the vector,
    // so no two threads write to the same memory.
    std::vector<BoardResult> results(boards.size());
    std::vector<std::exception_ptr> errors(static_cast<std::size_t>(threadCount));
    std::atomic<std::size_t> next{0};

    const auto work = [&](std::size_t worker) {
        try {
            for (std::size_t i = next++; i < boards.size(); i = next++) {
                results[i] = evaluateBoard(root, boards[i], settings);
            }
        } catch (...) {
            // An exception that leaves a thread would end the program.
            errors[worker] = std::current_exception();
            next = boards.size();
        }
    };

    std::vector<std::thread> threads;
    for (std::size_t worker = 0; worker < errors.size(); ++worker) {
        threads.emplace_back(work, worker);
    }
    for (std::thread& thread : threads) {
        thread.join();
    }
    for (const std::exception_ptr& error : errors) {
        if (error) {
            std::rethrow_exception(error);
        }
    }
    return results;
}

void writeCsv(const std::string& path, const std::vector<Board>& boards,
              const std::vector<BoardResult>& results) {
    std::ofstream csv(path);
    csv << "image,true_positives,false_positives,false_negatives\n";
    for (std::size_t i = 0; i < boards.size(); ++i) {
        const Counts& counts = results[i].counts;
        csv << boards[i].imageName << ',' << counts.truePositives << ',' << counts.falsePositives
            << ',' << counts.falseNegatives << '\n';
    }
    if (!csv) {
        throw std::runtime_error("Could not write file: " + path);
    }
}

void printSummary(const std::vector<BoardResult>& results) {
    Counts total;
    std::array<int, 7> labelled{};
    std::array<int, 7> found{};
    double iouSum = 0.0;
    for (const BoardResult& result : results) {
        total.truePositives += result.counts.truePositives;
        total.falsePositives += result.counts.falsePositives;
        total.falseNegatives += result.counts.falseNegatives;
        iouSum += result.iouSum;
        for (std::size_t type = 0; type < labelled.size(); ++type) {
            labelled[type] += result.labelled[type];
            found[type] += result.found[type];
        }
    }

    std::cout << std::fixed << std::setprecision(4) << "Boards:          " << results.size() << '\n'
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
    if (argc != 5 && argc != 6) {
        std::cerr << "Usage: evaluate_dataset <PCBData directory> <split file> <none|whole|tiles> "
                     "<threads> [per-board csv]\n";
        return 1;
    }
    try {
        const fs::path root = argv[1];
        const DetectorSettings settings = tunedSettings(parseAlignment(argv[3]));
        const int threadCount = std::stoi(argv[4]);
        if (threadCount < 1 || threadCount > 64) {
            throw std::runtime_error("The number of threads must be between 1 and 64");
        }
        // Boards run in parallel, so OpenCV must not start threads of its own.
        cv::setNumThreads(1);

        const std::vector<Board> boards = loadSplit(root / argv[2]);
        const auto start = std::chrono::steady_clock::now();
        const std::vector<BoardResult> results =
            evaluateBoards(root, boards, settings, threadCount);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;

        printSummary(results);
        std::cout << "\nTime: " << std::setprecision(2) << elapsed.count() << " s with "
                  << threadCount << " threads, " << static_cast<double>(boards.size()) / elapsed.count()
                  << " boards per second\n";
        if (argc == 6) {
            writeCsv(argv[5], boards, results);
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
