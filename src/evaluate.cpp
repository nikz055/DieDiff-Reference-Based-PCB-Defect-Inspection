#include "evaluate.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

std::vector<Label> loadLabels(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        throw std::runtime_error("Could not read labels: " + path);
    }

    std::vector<Label> labels;
    std::string line;
    while (std::getline(file, line)) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) {
            continue;
        }
        std::istringstream values(line);
        int x1, y1, x2, y2, type;
        if (!(values >> x1 >> y1 >> x2 >> y2 >> type) || x2 <= x1 || y2 <= y1 || type < 1 ||
            type > 6) {
            throw std::runtime_error("Invalid label in " + path + ": " + line);
        }
        labels.push_back({cv::Rect(x1, y1, x2 - x1, y2 - y1), type});
    }
    return labels;
}

double intersectionOverUnion(const cv::Rect& a, const cv::Rect& b) {
    const int left = std::max(a.x, b.x);
    const int top = std::max(a.y, b.y);
    const int right = std::min(a.x + a.width, b.x + b.width);
    const int bottom = std::min(a.y + a.height, b.y + b.height);
    if (right <= left || bottom <= top) {
        return 0.0;
    }

    const double intersection = static_cast<double>(right - left) * (bottom - top);
    const double areaA = static_cast<double>(a.width) * a.height;
    const double areaB = static_cast<double>(b.width) * b.height;
    return intersection / (areaA + areaB - intersection);
}

std::vector<int> matchDetections(const std::vector<cv::Rect>& detections,
                                 const std::vector<Label>& labels, double minIou) {
    struct Pair {
        double iou;
        int detection;
        int label;
    };

    std::vector<Pair> pairs;
    for (int d = 0; d < static_cast<int>(detections.size()); ++d) {
        for (int l = 0; l < static_cast<int>(labels.size()); ++l) {
            const double iou = intersectionOverUnion(detections[d], labels[l].box);
            if (iou > minIou) {
                pairs.push_back({iou, d, l});
            }
        }
    }
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const Pair& a, const Pair& b) { return a.iou > b.iou; });

    std::vector<int> detectionForLabel(labels.size(), -1);
    std::vector<bool> detectionUsed(detections.size(), false);
    for (const Pair& pair : pairs) {
        if (detectionForLabel[pair.label] == -1 && !detectionUsed[pair.detection]) {
            detectionForLabel[pair.label] = pair.detection;
            detectionUsed[pair.detection] = true;
        }
    }
    return detectionForLabel;
}

double precision(const Counts& counts) {
    const int detections = counts.truePositives + counts.falsePositives;
    return detections == 0 ? 0.0 : static_cast<double>(counts.truePositives) / detections;
}

double recall(const Counts& counts) {
    const int labels = counts.truePositives + counts.falseNegatives;
    return labels == 0 ? 0.0 : static_cast<double>(counts.truePositives) / labels;
}

double f1Score(const Counts& counts) {
    const double p = precision(counts);
    const double r = recall(counts);
    return p + r == 0.0 ? 0.0 : 2.0 * p * r / (p + r);
}
