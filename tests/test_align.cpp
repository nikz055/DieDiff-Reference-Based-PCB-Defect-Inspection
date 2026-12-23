#include "align.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <iostream>

int failures = 0;

void check(bool condition, const char* description) {
    std::cout << (condition ? "ok    " : "FAIL  ") << description << '\n';
    if (!condition) {
        ++failures;
    }
}

int differingPixels(const cv::Mat& a, const cv::Mat& b) {
    cv::Mat difference;
    cv::absdiff(a, b, difference);
    return cv::countNonZero(difference);
}

// Black rectangles at random places on white, larger than any image used below.
cv::Mat makeBoard() {
    cv::RNG rng(1);
    cv::Mat board(400, 400, CV_8UC1, cv::Scalar(255));
    for (int i = 0; i < 250; ++i) {
        const cv::Rect pad(rng.uniform(0, 390), rng.uniform(0, 390), rng.uniform(5, 25),
                           rng.uniform(5, 25));
        cv::rectangle(board, pad, cv::Scalar(0), cv::FILLED);
    }
    return board;
}

// The part of the board that shows reference pixel p at p + shift.
cv::Mat view(const cv::Mat& board, const cv::Point& shift) {
    return board(cv::Rect(cv::Point(40, 40) - shift, cv::Size(320, 320))).clone();
}

int main() {
    const cv::Mat board = makeBoard();
    const cv::Mat reference = view(board, cv::Point(0, 0));

    check(findShift(reference, reference) == cv::Point(0, 0), "identical images have no shift");
    check(findShift(reference, view(board, cv::Point(7, -4))) == cv::Point(7, -4),
          "a known shift is recovered with the correct direction");

    const cv::Mat moved = view(board, cv::Point(7, -4));
    check(differingPixels(reference, moved) > 0 &&
              differingPixels(alignWholeImage(reference, moved), moved) == 0,
          "whole-image alignment removes a single shift, including at the borders");

    // Left half moved by 1 pixel, right half by 3: no single shift fits both.
    cv::Mat bent = view(board, cv::Point(1, 0));
    const cv::Rect rightHalf(160, 0, 160, 320);
    view(board, cv::Point(3, 0))(rightHalf).copyTo(bent(rightHalf));
    check(differingPixels(alignWholeImage(reference, bent), bent) > 0,
          "whole-image alignment cannot fix two different shifts");
    check(differingPixels(alignTiles(reference, bent, findShift(reference, bent), 80, 4), bent) == 0,
          "tile alignment fixes two different shifts");
    check(alignTiles(reference, bent, findShift(reference, bent), 90, 4).size() == bent.size(),
          "tile size need not divide the image size");

    // A real defect must still be visible after alignment.
    cv::Mat defective = moved.clone();
    const cv::Rect defect(150, 150, 12, 12);
    cv::bitwise_not(defective(defect), defective(defect));
    const cv::Mat aligned = alignTiles(reference, defective, findShift(reference, defective), 80, 4);
    check(differingPixels(aligned(defect), defective(defect)) == defect.area() &&
              differingPixels(aligned, defective) == defect.area(),
          "tile alignment keeps a defect and adds no other difference");

    const cv::Mat blank(320, 320, CV_8UC1, cv::Scalar(255));
    check(differingPixels(alignTiles(blank, blank, findShift(blank, blank), 80, 4), blank) == 0,
          "a board without any pattern does not break alignment");

    std::cout << (failures == 0 ? "All checks passed\n" : "Some checks failed\n");
    return failures == 0 ? 0 : 1;
}
