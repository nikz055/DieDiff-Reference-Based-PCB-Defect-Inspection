#include "compare.hpp"

#include <opencv2/core.hpp>

#include <iostream>

int failures = 0;

void check(bool condition, const char* description) {
    std::cout << (condition ? "ok    " : "FAIL  ") << description << '\n';
    if (!condition) {
        ++failures;
    }
}

bool sameImage(const cv::Mat& a, const cv::Mat& b) {
    return a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0;
}

void testKnownPixels() {
    //                                     same  brighter  darker  extremes
    const cv::Mat reference = (cv::Mat_<uchar>(1, 5) << 50, 10, 20, 0, 255);
    const cv::Mat test = (cv::Mat_<uchar>(1, 5) << 50, 20, 10, 255, 0);

    const cv::Mat expectedDifference = (cv::Mat_<uchar>(1, 5) << 0, 10, 10, 255, 255);
    const cv::Mat expectedMissing = (cv::Mat_<uchar>(1, 5) << 0, 10, 0, 255, 0);
    const cv::Mat expectedExtra = (cv::Mat_<uchar>(1, 5) << 0, 0, 10, 0, 255);

    check(sameImage(absoluteDifference(reference, test), expectedDifference),
          "absolute difference matches values worked out by hand");
    check(sameImage(missingCopper(reference, test), expectedMissing),
          "missing copper keeps only brighter pixels");
    check(sameImage(extraCopper(reference, test), expectedExtra),
          "extra copper keeps only darker pixels");
}

void testAgainstOpenCV() {
    cv::RNG rng(1);
    cv::Mat reference(60, 80, CV_8UC1);
    cv::Mat test(60, 80, CV_8UC1);
    rng.fill(reference, cv::RNG::UNIFORM, 0, 256);
    rng.fill(test, cv::RNG::UNIFORM, 0, 256);

    cv::Mat expected;
    cv::absdiff(reference, test, expected);
    check(sameImage(absoluteDifference(reference, test), expected),
          "hand-written loop agrees with cv::absdiff");

    const cv::Mat sum = missingCopper(reference, test) + extraCopper(reference, test);
    check(sameImage(sum, expected), "missing plus extra equals the absolute difference");

    // An ROI has gaps between its rows, so this catches errors in row stepping.
    const cv::Rect region(7, 5, 30, 20);
    check(sameImage(absoluteDifference(reference(region), test(region)), expected(region)),
          "loop is correct on a non-continuous region");
}

void testBrokenTrackAndIsland() {
    cv::Mat reference(20, 40, CV_8UC1, cv::Scalar(255));
    reference(cv::Rect(0, 8, 40, 4)).setTo(0);  // copper track

    cv::Mat test = reference.clone();
    test(cv::Rect(10, 8, 3, 4)).setTo(255);  // open: 12 pixels of copper removed
    test(cv::Rect(30, 15, 2, 2)).setTo(0);   // island: 4 pixels of copper added

    check(cv::countNonZero(missingCopper(reference, test)) == 12, "open appears as missing copper");
    check(cv::countNonZero(extraCopper(reference, test)) == 4, "island appears as extra copper");
}

void testPolarityColours() {
    const cv::Mat missing = (cv::Mat_<uchar>(1, 2) << 255, 0);
    const cv::Mat extra = (cv::Mat_<uchar>(1, 2) << 0, 255);
    const cv::Mat drawn = drawPolarity(missing, extra);

    check(drawn.at<cv::Vec3b>(0, 0) == cv::Vec3b(0, 0, 255), "missing copper is drawn in red");
    check(drawn.at<cv::Vec3b>(0, 1) == cv::Vec3b(255, 255, 0), "extra copper is drawn in cyan");
}

void testRejectsDifferentSizes() {
    const cv::Mat small(10, 10, CV_8UC1, cv::Scalar(0));
    const cv::Mat large(10, 11, CV_8UC1, cv::Scalar(0));

    bool rejected = false;
    try {
        absoluteDifference(small, large);
    } catch (const cv::Exception&) {
        rejected = true;
    }
    check(rejected, "images of different sizes are rejected");
}

int main() {
    testKnownPixels();
    testAgainstOpenCV();
    testBrokenTrackAndIsland();
    testPolarityColours();
    testRejectsDifferentSizes();

    std::cout << (failures == 0 ? "All checks passed\n" : "Some checks failed\n");
    return failures == 0 ? 0 : 1;
}
