#include "evaluate.hpp"

#include <opencv2/core.hpp>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int failures = 0;

void check(bool condition, const char* description) {
    std::cout << (condition ? "ok    " : "FAIL  ") << description << '\n';
    if (!condition) {
        ++failures;
    }
}

bool near(double a, double b) {
    return std::abs(a - b) < 1e-9;
}

void testIntersectionOverUnion() {
    const cv::Rect a(0, 0, 10, 10);
    check(near(intersectionOverUnion(a, a), 1.0), "identical boxes have IoU 1");
    check(near(intersectionOverUnion(a, cv::Rect(20, 0, 10, 10)), 0.0), "separate boxes have IoU 0");
    check(near(intersectionOverUnion(a, cv::Rect(10, 0, 10, 10)), 0.0), "touching boxes have IoU 0");
    check(near(intersectionOverUnion(a, cv::Rect(5, 0, 10, 10)), 50.0 / 150.0),
          "half-shifted boxes have IoU 1/3");
    check(near(intersectionOverUnion(cv::Rect(5, 5, 15, 15), cv::Rect(0, 0, 30, 30)), 0.25),
          "a tight box inside a large one has a low IoU");
}

void testMatching() {
    const std::vector<Label> labels = {{cv::Rect(0, 0, 10, 10), 1}, {cv::Rect(100, 0, 10, 10), 2}};

    // Two detections on the first label: the closer one must win.
    const std::vector<cv::Rect> detections = {cv::Rect(3, 0, 10, 10), cv::Rect(1, 0, 10, 10)};
    const std::vector<int> matches = matchDetections(detections, labels, 0.33);
    check(matches[0] == 1, "the detection with the best overlap is matched");
    check(matches[1] == -1, "a label without a detection stays unmatched");

    // One large detection covering two labels may count only once.
    const std::vector<Label> close = {{cv::Rect(0, 0, 10, 10), 1}, {cv::Rect(10, 0, 10, 10), 1}};
    const std::vector<int> shared = matchDetections({cv::Rect(0, 0, 20, 10)}, close, 0.33);
    check((shared[0] == 0) != (shared[1] == 0), "one detection cannot match two labels");

    check(matchDetections({}, labels, 0.33) == std::vector<int>({-1, -1}),
          "no detections means no matches");
}

void testScores() {
    const Counts counts{8, 2, 4};
    check(near(precision(counts), 0.8), "precision of 8 correct and 2 false is 0.8");
    check(near(recall(counts), 8.0 / 12.0), "recall of 8 found and 4 missed is 2/3");
    check(near(f1Score(counts), 8.0 / 11.0), "F1 of the same counts is 8/11");
    check(near(f1Score(Counts{}), 0.0), "empty counts do not divide by zero");
}

void testLoadLabels() {
    const std::string path = "test_labels.tmp";
    std::ofstream(path) << "10 20 40 60 3\n\n1 2 3 4 6";
    const std::vector<Label> labels = loadLabels(path);
    check(labels.size() == 2 && labels[0].box == cv::Rect(10, 20, 30, 40) && labels[0].type == 3,
          "corner coordinates become x, y, width and height");

    bool rejected = false;
    std::ofstream(path) << "10 20 5 60 3\n";
    try {
        loadLabels(path);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    check(rejected, "a label with x2 before x1 is rejected");
    std::remove(path.c_str());
}

int main() {
    testIntersectionOverUnion();
    testMatching();
    testScores();
    testLoadLabels();

    std::cout << (failures == 0 ? "All checks passed\n" : "Some checks failed\n");
    return failures == 0 ? 0 : 1;
}
