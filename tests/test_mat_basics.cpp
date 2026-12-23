#include <opencv2/core.hpp>

#include <iostream>

int failures = 0;

// Used instead of assert(), which is compiled out in Release builds.
void check(bool condition, const char* description) {
    std::cout << (condition ? "ok    " : "FAIL  ") << description << '\n';
    if (!condition) {
        ++failures;
    }
}

void testCopies() {
    cv::Mat original(2, 3, CV_8UC1, cv::Scalar(10));
    cv::Mat shared = original;
    cv::Mat independent = original.clone();

    original.at<uchar>(0, 0) = 99;

    check(shared.at<uchar>(0, 0) == 99, "assignment shares pixel data");
    check(independent.at<uchar>(0, 0) == 10, "clone() copies pixel data");
}

void testRegionOfInterest() {
    cv::Mat image(4, 6, CV_8UC1, cv::Scalar(0));
    cv::Mat roi = image(cv::Rect(1, 1, 3, 2));  // x, y, width, height

    roi.setTo(255);

    check(image.at<uchar>(1, 1) == 255, "writing to an ROI changes the parent image");
    check(cv::countNonZero(image) == 6, "only the 3x2 ROI was changed");
    check(roi.step == image.step, "an ROI keeps the parent's row stride");
    check(!roi.isContinuous(), "a narrow ROI is not continuous in memory");
}

void testSubtraction() {
    const uchar a = 10;
    const uchar b = 20;
    check(static_cast<uchar>(a - b) == 246, "uchar conversion wraps around");

    const cv::Mat matA(1, 1, CV_8UC1, cv::Scalar(a));
    const cv::Mat matB(1, 1, CV_8UC1, cv::Scalar(b));

    cv::Mat saturated;
    cv::subtract(matA, matB, saturated);
    check(saturated.at<uchar>(0, 0) == 0, "cv::subtract saturates at zero");

    cv::Mat absolute;
    cv::absdiff(matA, matB, absolute);
    check(absolute.at<uchar>(0, 0) == 10, "cv::absdiff keeps the magnitude");
}

int main() {
    testCopies();
    testRegionOfInterest();
    testSubtraction();

    std::cout << (failures == 0 ? "All checks passed\n" : "Some checks failed\n");
    return failures == 0 ? 0 : 1;
}
