#include "detect.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <iostream>
#include <vector>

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

void testThresholdKnownPixels() {
    const cv::Mat image = (cv::Mat_<uchar>(1, 5) << 0, 127, 128, 129, 255);
    const cv::Mat mask = applyThreshold(image, 128);

    check(mask.at<uchar>(0, 4) == 255, "a pixel above the threshold becomes 255");
    check(mask.at<uchar>(0, 0) == 0, "a pixel below the threshold becomes 0");
    check(mask.at<uchar>(0, 2) == 0, "a pixel equal to the threshold becomes 0");
    check(mask.at<uchar>(0, 3) == 255, "a pixel just above the threshold becomes 255");
}

void testThresholdAgainstOpenCV() {
    cv::RNG rng(1);
    cv::Mat image(60, 80, CV_8UC1);
    rng.fill(image, cv::RNG::UNIFORM, 0, 256);
    const cv::Mat original = image.clone();

    cv::Mat expected;
    cv::threshold(image, expected, 100, 255, cv::THRESH_BINARY);

    check(sameImage(applyThreshold(image, 100), expected), "whole image agrees with cv::threshold");
    check(sameImage(image, original), "the input image is not modified");

    const cv::Rect region(7, 5, 30, 20);
    check(sameImage(applyThreshold(image(region), 100), expected(region)),
          "result is correct on a non-continuous region");
}

void testRemoveThinRegions() {
    cv::Mat mask = cv::Mat::zeros(30, 40, CV_8UC1);
    mask(cv::Rect(0, 3, 40, 3)).setTo(255);  // line, 3 pixels thick
    const cv::Rect blob(10, 15, 6, 5);
    mask(blob).setTo(255);

    cv::Mat blobOnly = cv::Mat::zeros(mask.size(), CV_8UC1);
    blobOnly(blob).setTo(255);

    check(sameImage(removeThinRegions(mask, 4), blobOnly),
          "size 4 removes a 3-pixel line and leaves the blob in place");
    check(sameImage(removeThinRegions(mask, 3), mask), "size 3 keeps a 3-pixel line");
    check(sameImage(removeThinRegions(mask, 1), mask), "size 1 changes nothing");
}

void testFindRegionsKnownShapes() {
    cv::Mat mask = cv::Mat::zeros(10, 12, CV_8UC1);
    mask(cv::Rect(1, 2, 3, 2)).setTo(255);
    mask.at<uchar>(6, 7) = 255;  // two pixels touching only at a corner
    mask.at<uchar>(7, 8) = 255;

    const std::vector<Region> regions = findRegions(mask, 1);
    check(regions.size() == 2, "pixels touching at a corner form one region");
    if (regions.size() == 2) {
        check(regions[0].box == cv::Rect(1, 2, 3, 2) && regions[0].area == 6,
              "rectangle has the correct box and area");
        check(regions[1].box == cv::Rect(7, 6, 2, 2) && regions[1].area == 2,
              "area counts pixels, not the size of the box");
    }
    check(findRegions(mask, 3).size() == 1, "regions below the minimum area are ignored");
    check(findRegions(cv::Mat::zeros(5, 5, CV_8UC1), 1).empty(), "an empty mask has no regions");
}

void testFindRegionsAgainstOpenCV() {
    cv::RNG rng(1);
    cv::Mat noise(80, 100, CV_8UC1);
    rng.fill(noise, cv::RNG::UNIFORM, 0, 256);
    const cv::Mat mask = applyThreshold(noise, 170);

    cv::Mat labels, stats, centroids;
    const int count = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8);
    const std::vector<Region> regions = findRegions(mask, 1);

    // Label 0 is the background. Order may differ, so look each region up.
    bool allFound = static_cast<int>(regions.size()) == count - 1;
    for (const Region& region : regions) {
        bool found = false;
        for (int label = 1; label < count; ++label) {
            const cv::Rect box(stats.at<int>(label, cv::CC_STAT_LEFT),
                               stats.at<int>(label, cv::CC_STAT_TOP),
                               stats.at<int>(label, cv::CC_STAT_WIDTH),
                               stats.at<int>(label, cv::CC_STAT_HEIGHT));
            if (box == region.box && stats.at<int>(label, cv::CC_STAT_AREA) == region.area) {
                found = true;
            }
        }
        allFound = allFound && found;
    }
    check(count > 10 && allFound, "regions agree with cv::connectedComponentsWithStats");
}

void testGrowAndMerge() {
    const cv::Size size(100, 50);
    const std::vector<Region> grown = growAndMerge({{cv::Rect(2, 20, 6, 6), 30}}, 5, size);
    check(grown.size() == 1 && grown[0].box == cv::Rect(0, 15, 13, 16),
          "a box grows on every side and is clipped to the image");

    // The first and second only overlap once the third has joined the first.
    const std::vector<Region> chain = growAndMerge(
        {{cv::Rect(0, 0, 10, 10), 1}, {cv::Rect(18, 0, 10, 10), 2}, {cv::Rect(8, 0, 12, 10), 3}}, 0,
        size);
    check(chain.size() == 1 && chain[0].box == cv::Rect(0, 0, 28, 10) && chain[0].area == 6,
          "a chain of overlapping boxes becomes one");

    // The last two boxes surround the first only after they have been joined.
    const std::vector<Region> late = growAndMerge(
        {{cv::Rect(10, 10, 5, 5), 1}, {cv::Rect(0, 0, 8, 30), 1}, {cv::Rect(4, 22, 30, 8), 1}}, 0,
        size);
    check(late.size() == 1, "a box that grows later is compared with earlier boxes");

    check(growAndMerge({{cv::Rect(0, 0, 5, 5), 1}, {cv::Rect(30, 0, 5, 5), 1}}, 2, size).size() == 2,
          "boxes that stay apart are not merged");
}

void testDetectDefects() {
    cv::Mat reference(60, 100, CV_8UC1, cv::Scalar(255));
    reference(cv::Rect(0, 20, 100, 10)).setTo(0);  // copper track

    cv::Mat test = reference.clone();
    test(cv::Rect(40, 20, 8, 10)).setTo(255);  // open
    test(cv::Rect(70, 45, 10, 10)).setTo(0);    // island of copper
    test(cv::Rect(0, 30, 100, 1)).setTo(0);    // track edge moved by one pixel

    DetectorSettings settings = tunedSettings(Alignment::None);
    settings.boxMargin = 0;  // so that boxes can be compared exactly
    const std::vector<Defect> defects = detectDefects(reference, test, settings);
    check(defects.size() == 2, "both defects are found and the moved edge is ignored");
    if (defects.size() == 2) {
        check(defects[0].missingCopper && defects[0].region.box == cv::Rect(40, 20, 8, 10),
              "open is located and reported as missing copper");
        check(!defects[1].missingCopper && defects[1].region.box == cv::Rect(70, 45, 10, 10),
              "island is located and reported as extra copper");
    }
    check(detectDefects(reference, reference, DetectorSettings{}).empty(),
          "identical images have no defects");
}

int main() {
    testThresholdKnownPixels();
    testThresholdAgainstOpenCV();
    testRemoveThinRegions();
    testFindRegionsKnownShapes();
    testFindRegionsAgainstOpenCV();
    testGrowAndMerge();
    testDetectDefects();

    std::cout << (failures == 0 ? "All checks passed\n" : "Some checks failed\n");
    return failures == 0 ? 0 : 1;
}
