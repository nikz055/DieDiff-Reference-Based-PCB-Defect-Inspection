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
    int openingSize = 5;  // thinner regions are removed; 1 disables this step
    int minArea = 25;     // smaller regions are ignored
    int boxMargin = 14;   // pixels added on every side of a region
};

// Returns a mask that is 255 where the pixel is greater than the threshold and
// 0 everywhere else. Expects an 8-bit, single-channel image.
cv::Mat applyThreshold(const cv::Mat& image, int threshold);

// Morphological opening: erosion removes regions narrower than size, then
// dilation restores the regions that survived.
cv::Mat removeThinRegions(const cv::Mat& mask, int size);

// Groups touching non-zero pixels, including diagonal neighbours.
std::vector<Region> findRegions(const cv::Mat& mask, int minArea);

// Grows each box by margin pixels, clipped to the image, and joins the boxes that
// then overlap.
std::vector<Region> growAndMerge(std::vector<Region> regions, int margin, const cv::Size& imageSize);

std::vector<Defect> detectDefects(const cv::Mat& reference, const cv::Mat& test,
                                  const DetectorSettings& settings);

// Colour copy of the image with missing copper boxed in red and extra in blue.
cv::Mat drawDefects(const cv::Mat& image, const std::vector<Defect>& defects);
