#include "align.hpp"

#include <opencv2/imgproc.hpp>

#include <cstdlib>

namespace {

const int strongDifference = 128;

// Copies the reference pixels that land inside tile after the shift.
void copyShifted(const cv::Mat& reference, const cv::Rect& tile, const cv::Point& shift,
                 cv::Mat& result) {
    const cv::Rect image(cv::Point(0, 0), reference.size());
    const cv::Rect source = (tile - shift) & image;
    if (!source.empty()) {
        reference(source).copyTo(result(source + shift));
    }
}

// Counts strongly differing pixels, but stops after the first row that takes the
// count above limit: such a position has already lost.
int countDifferences(const cv::Mat& reference, const cv::Mat& test, const cv::Rect& tile,
                     const cv::Point& shift, int limit) {
    const cv::Rect image(cv::Point(0, 0), reference.size());
    const cv::Rect source = (tile - shift) & image;
    int count = 0;
    for (int y = source.y; y < source.y + source.height && count <= limit; ++y) {
        const uchar* referenceRow = reference.ptr<uchar>(y) + source.x;
        const uchar* testRow = test.ptr<uchar>(y + shift.y) + source.x + shift.x;
        for (int x = 0; x < source.width; ++x) {
            count += std::abs(referenceRow[x] - testRow[x]) > strongDifference;
        }
    }
    return count;
}

cv::Point findTileShift(const cv::Mat& reference, const cv::Mat& test, const cv::Rect& tile,
                        const cv::Point& start, int range) {
    cv::Point best = start;
    int bestCount = countDifferences(reference, test, tile, start, tile.area());
    int bestDistance = 0;
    for (int dy = -range; dy <= range; ++dy) {
        for (int dx = -range; dx <= range; ++dx) {
            const cv::Point shift = start + cv::Point(dx, dy);
            const int count = countDifferences(reference, test, tile, shift, bestCount);
            const int distance = std::abs(dx) + std::abs(dy);
            // On a tie, stay closer to the whole-image shift.
            if (count < bestCount || (count == bestCount && distance < bestDistance)) {
                best = shift;
                bestCount = count;
                bestDistance = distance;
            }
        }
    }
    return best;
}

}  // namespace

cv::Point findShift(const cv::Mat& reference, const cv::Mat& test) {
    CV_Assert(!reference.empty() && reference.size() == test.size());
    CV_Assert(reference.type() == CV_8UC1 && test.type() == CV_8UC1);

    cv::Mat referenceFloat;
    cv::Mat testFloat;
    reference.convertTo(referenceFloat, CV_32F);
    test.convertTo(testFloat, CV_32F);

    // The window fades the borders, which the Fourier transform would otherwise
    // treat as strong edges.
    cv::Mat window;
    cv::createHanningWindow(window, reference.size(), CV_32F);
    const cv::Point2d shift = cv::phaseCorrelate(referenceFloat, testFloat, window);
    return cv::Point(cvRound(shift.x), cvRound(shift.y));
}

cv::Mat alignWholeImage(const cv::Mat& reference, const cv::Mat& test) {
    cv::Mat result = test.clone();
    copyShifted(reference, cv::Rect(cv::Point(0, 0), test.size()), findShift(reference, test),
                result);
    return result;
}

cv::Mat alignTiles(const cv::Mat& reference, const cv::Mat& test, const cv::Point& start,
                   int tileSize, int range) {
    CV_Assert(!reference.empty() && reference.size() == test.size());
    CV_Assert(reference.type() == CV_8UC1 && test.type() == CV_8UC1);
    CV_Assert(tileSize > 0 && range >= 0);
    const cv::Rect image(cv::Point(0, 0), test.size());

    cv::Mat result = test.clone();
    for (int y = 0; y < test.rows; y += tileSize) {
        for (int x = 0; x < test.cols; x += tileSize) {
            const cv::Rect tile = cv::Rect(x, y, tileSize, tileSize) & image;
            copyShifted(reference, tile, findTileShift(reference, test, tile, start, range), result);
        }
    }
    return result;
}
