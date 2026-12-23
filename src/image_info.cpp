#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstddef>
#include <iostream>
#include <string>

// Counts pixels that are neither near-black nor near-white. In a perfectly
// binarised image this is zero.
std::size_t countMidtones(const cv::Mat& gray) {
    const int low = 32;
    const int high = 223;

    std::size_t count = 0;
    for (int y = 0; y < gray.rows; ++y) {
        const uchar* row = gray.ptr<uchar>(y);
        for (int x = 0; x < gray.cols; ++x) {
            if (row[x] > low && row[x] < high) {
                ++count;
            }
        }
    }
    return count;
}

int main(int argc, char** argv) {
    const bool show = argc == 3 && std::string(argv[2]) == "--show";
    if (argc != 2 && !show) {
        std::cerr << "Usage: image_info <image> [--show]\n";
        return 1;
    }

    const cv::Mat gray = cv::imread(argv[1], cv::IMREAD_GRAYSCALE);
    if (gray.empty()) {
        std::cerr << "Could not read image: " << argv[1] << '\n';
        return 1;
    }

    double minValue = 0.0;
    double maxValue = 0.0;
    cv::minMaxLoc(gray, &minValue, &maxValue);

    std::cout << "Size (width x height): " << gray.cols << " x " << gray.rows << '\n'
              << "Channels:              " << gray.channels() << '\n'
              << "Type:                  " << cv::typeToString(gray.type()) << '\n'
              << "Bytes per row (step):  " << gray.step << '\n'
              << "Continuous:            " << (gray.isContinuous() ? "yes" : "no") << '\n'
              << "Min / max / mean:      " << minValue << " / " << maxValue << " / "
              << cv::mean(gray)[0] << '\n'
              << "Midtone pixels:        " << countMidtones(gray) << " of " << gray.total()
              << '\n';

    if (show) {
        cv::imshow("image", gray);
        cv::waitKey(0);
    }
    return 0;
}
