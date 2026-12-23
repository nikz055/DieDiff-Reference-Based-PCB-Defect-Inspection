// Draws a simple board and a copy with six planted defects, one of each DeepPCB
// type. The copy is also moved and rotated slightly, like a real test image.

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

const cv::Scalar copper(0);
const cv::Scalar background(255);

void drawTrack(cv::Mat& board, const std::vector<cv::Point>& points) {
    cv::polylines(board, points, false, copper, 11);
}

cv::Mat drawReference() {
    cv::Mat board(640, 640, CV_8UC1, background);

    // Two rows of chip pads, each pad connected to a round pad.
    for (int i = 0; i < 7; ++i) {
        const int x = 110 + i * 70;
        cv::rectangle(board, cv::Rect(x - 13, 225, 26, 50), copper, cv::FILLED);
        cv::rectangle(board, cv::Rect(x - 13, 365, 26, 50), copper, cv::FILLED);
        const int bend = (i - 3) * 14;
        drawTrack(board, {{x, 230}, {x, 170}, {x + bend, 130}, {x + bend, 75}});
        drawTrack(board, {{x, 410}, {x, 470}, {x + bend, 510}, {x + bend, 565}});
        for (const int y : {70, 570}) {
            cv::circle(board, cv::Point(x + bend, y), 20, copper, cv::FILLED);
            cv::circle(board, cv::Point(x + bend, y), 7, background, cv::FILLED);
        }
    }
    cv::rectangle(board, cv::Rect(110, 300, 420, 40), copper, cv::FILLED);
    drawTrack(board, {{20, 20}, {20, 620}});
    drawTrack(board, {{620, 20}, {620, 620}});
    return board;
}

cv::Mat drawTest(const cv::Mat& reference) {
    cv::Mat board = reference.clone();
    cv::rectangle(board, cv::Rect(170, 185, 20, 12), background, cv::FILLED);     // open
    cv::rectangle(board, cv::Rect(263, 390, 44, 8), copper, cv::FILLED);          // short
    cv::circle(board, cv::Point(400, 340), 8, background, cv::FILLED);            // mousebite
    cv::rectangle(board, cv::Rect(465, 445, 14, 9), copper, cv::FILLED);          // spur
    cv::ellipse(board, cv::Point(570, 320), cv::Size(9, 6), 30, 0, 360, copper, cv::FILLED);
    cv::circle(board, cv::Point(230, 320), 6, background, cv::FILLED);            // pin-hole

    cv::Mat movement = cv::getRotationMatrix2D(cv::Point2f(320, 320), 0.25, 1.0);
    movement.at<double>(0, 2) += 5;
    movement.at<double>(1, 2) -= 3;
    cv::Mat moved;
    cv::warpAffine(board, moved, movement, board.size(), cv::INTER_NEAREST, cv::BORDER_CONSTANT,
                   background);
    return moved;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: make_demo_board <output directory>\n";
        return 1;
    }
    const fs::path directory = argv[1];
    std::error_code error;
    fs::create_directories(directory, error);

    const cv::Mat reference = drawReference();
    if (error || !cv::imwrite((directory / "reference.png").string(), reference) ||
        !cv::imwrite((directory / "test.png").string(), drawTest(reference))) {
        std::cerr << "Could not write to: " << directory << '\n';
        return 1;
    }
    return 0;
}
