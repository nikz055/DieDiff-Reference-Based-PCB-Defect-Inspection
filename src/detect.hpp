#pragma once

#include <opencv2/core.hpp>

#include <vector>

struct Region {
    cv::Rect box;
    int area = 0;  // number of pixels, not the area of the box
};

struct Defect {
    Region region;
    bool missingCopper = false;  // false means extra copper
};

struct DetectorSettings {
    int threshold = 128;
    int medianSize = 3;   // odd filter width; 1 disables this step
    int openingSize = 4;  // thinner regions are removed; 1 disables this step
    int minArea = 1;      // smaller regions are ignored
};

// Returns a mask that is 255 where the pixel is greater than the threshold and
// 0 everywhere else. Expects an 8-bit, single-channel image.
cv::Mat applyThreshold(const cv::Mat& image, int threshold);

// Morphological opening: erosion removes regions narrower than size, then
// dilation restores the regions that survived.
cv::Mat removeThinRegions(const cv::Mat& mask, int size);

// Groups touching non-zero pixels, including diagonal neighbours.
std::vector<Region> findRegions(const cv::Mat& mask, int minArea);

std::vector<Defect> detectDefects(const cv::Mat& reference, const cv::Mat& test,
                                  const DetectorSettings& settings);

// Colour copy of the image with missing copper boxed in red and extra in blue.
cv::Mat drawDefects(const cv::Mat& image, const std::vector<Defect>& defects);
