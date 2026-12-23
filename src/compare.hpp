#pragma once

#include <opencv2/core.hpp>

// All functions expect 8-bit, single-channel images of equal size, with dark
// copper on a light background.

// Size of the change at each pixel, ignoring its direction.
cv::Mat absoluteDifference(const cv::Mat& reference, const cv::Mat& test);

// How much brighter the test image is. Zero where it is equal or darker.
cv::Mat missingCopper(const cv::Mat& reference, const cv::Mat& test);

// How much darker the test image is. Zero where it is equal or brighter.
cv::Mat extraCopper(const cv::Mat& reference, const cv::Mat& test);

// Colour image with missing copper in red and extra copper in cyan.
cv::Mat drawPolarity(const cv::Mat& missing, const cv::Mat& extra);
