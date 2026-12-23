#pragma once

#include <opencv2/core.hpp>

#include <string>
#include <vector>

struct Label {
    cv::Rect box;
    int type = 0;  // DeepPCB defect type, 1 to 6
};

struct Counts {
    int truePositives = 0;
    int falsePositives = 0;
    int falseNegatives = 0;
};

// Reads lines of "x1 y1 x2 y2 type". Throws std::runtime_error on bad input.
std::vector<Label> loadLabels(const std::string& path);

double intersectionOverUnion(const cv::Rect& a, const cv::Rect& b);

// Pairs detections with labels, best overlap first. Each is used at most once,
// and a pair needs an IoU above minIou. Returns, for each label, the index of
// its detection or -1.
std::vector<int> matchDetections(const std::vector<cv::Rect>& detections,
                                 const std::vector<Label>& labels, double minIou);

// These return 0 when the value is undefined.
double precision(const Counts& counts);
double recall(const Counts& counts);
double f1Score(const Counts& counts);
