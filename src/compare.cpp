#include "compare.hpp"

#include <cstdlib>
#include <vector>

namespace {

void requireComparable(const cv::Mat& a, const cv::Mat& b) {
    CV_Assert(!a.empty());
    CV_Assert(a.type() == CV_8UC1 && b.type() == CV_8UC1);
    CV_Assert(a.size() == b.size());
}

}  // namespace

cv::Mat absoluteDifference(const cv::Mat& reference, const cv::Mat& test) {
    requireComparable(reference, test);

    cv::Mat result(reference.size(), CV_8UC1);
    for (int y = 0; y < reference.rows; ++y) {
        const uchar* referenceRow = reference.ptr<uchar>(y);
        const uchar* testRow = test.ptr<uchar>(y);
        uchar* resultRow = result.ptr<uchar>(y);

        for (int x = 0; x < reference.cols; ++x) {
            // Subtract as int so that negative values survive until abs().
            const int difference = static_cast<int>(testRow[x]) - static_cast<int>(referenceRow[x]);
            resultRow[x] = static_cast<uchar>(std::abs(difference));
        }
    }
    return result;
}

cv::Mat missingCopper(const cv::Mat& reference, const cv::Mat& test) {
    requireComparable(reference, test);

    // cv::subtract clamps negative results to zero, which leaves only the
    // pixels that became brighter.
    cv::Mat result;
    cv::subtract(test, reference, result);
    return result;
}

cv::Mat extraCopper(const cv::Mat& reference, const cv::Mat& test) {
    return missingCopper(test, reference);
}

cv::Mat drawPolarity(const cv::Mat& missing, const cv::Mat& extra) {
    requireComparable(missing, extra);

    // OpenCV stores colour as blue, green, red.
    const std::vector<cv::Mat> channels = {extra, extra, missing};
    cv::Mat result;
    cv::merge(channels, result);
    return result;
}
