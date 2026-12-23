#pragma once

#include <opencv2/core.hpp>

// A shift s means that reference pixel p appears at p + s in the test image.
//
// The reference is moved onto the test image, not the other way round, so that
// detections and labels keep the coordinates of the test image. Pixels with no
// reference data are copied from the test image and therefore show no difference.

// Estimates one shift for the whole image from the phase of the Fourier spectra.
cv::Point findShift(const cv::Mat& reference, const cv::Mat& test);

cv::Mat alignWholeImage(const cv::Mat& reference, const cv::Mat& test);

// Lets every tile move by up to range pixels from the start shift, to the position
// with the fewest strongly differing pixels.
cv::Mat alignTiles(const cv::Mat& reference, const cv::Mat& test, const cv::Point& start,
                   int tileSize, int range);
