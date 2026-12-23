#include "detect.hpp"

#include "align.hpp"
#include "compare.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstddef>
#include <queue>

cv::Mat applyThreshold(const cv::Mat& image, int threshold) {
    CV_Assert(!image.empty());
    CV_Assert(image.type() == CV_8UC1);

    cv::Mat mask = cv::Mat::zeros(image.size(), CV_8UC1);
    for (int y = 0; y < image.rows; ++y) {
        const uchar* imageRow = image.ptr<uchar>(y);
        uchar* maskRow = mask.ptr<uchar>(y);
        for (int x = 0; x < image.cols; ++x) {
            if (imageRow[x] > threshold) {
                maskRow[x] = 255;
            }
        }
    }
    return mask;
}

cv::Mat removeThinRegions(const cv::Mat& mask, int size) {
    CV_Assert(size >= 1);
    const cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(size, size));

    // An even kernel has no centre pixel. Mirroring the anchor for the dilation
    // stops the result from moving by one pixel.
    const cv::Point erodeAnchor(size / 2, size / 2);
    const cv::Point dilateAnchor(size - 1 - size / 2, size - 1 - size / 2);

    cv::Mat eroded;
    cv::Mat result;
    cv::erode(mask, eroded, kernel, erodeAnchor);
    cv::dilate(eroded, result, kernel, dilateAnchor);
    return result;
}

std::vector<Region> findRegions(const cv::Mat& mask, int minArea) {
    CV_Assert(mask.type() == CV_8UC1);

    std::vector<Region> regions;
    cv::Mat visited = cv::Mat::zeros(mask.size(), CV_8UC1);

    for (int y = 0; y < mask.rows; ++y) {
        for (int x = 0; x < mask.cols; ++x) {
            if (mask.at<uchar>(y, x) == 0 || visited.at<uchar>(y, x) != 0) {
                continue;
            }

            // Breadth-first search from the first unvisited pixel of a region.
            int left = x, right = x, top = y, bottom = y;
            int area = 0;
            std::queue<cv::Point> pending;
            pending.push(cv::Point(x, y));
            visited.at<uchar>(y, x) = 1;

            while (!pending.empty()) {
                const cv::Point current = pending.front();
                pending.pop();

                ++area;
                left = std::min(left, current.x);
                right = std::max(right, current.x);
                top = std::min(top, current.y);
                bottom = std::max(bottom, current.y);

                for (int ny = std::max(0, current.y - 1);
                     ny <= std::min(mask.rows - 1, current.y + 1); ++ny) {
                    for (int nx = std::max(0, current.x - 1);
                         nx <= std::min(mask.cols - 1, current.x + 1); ++nx) {
                        if (mask.at<uchar>(ny, nx) != 0 && visited.at<uchar>(ny, nx) == 0) {
                            // Mark when queued, so no pixel is queued twice.
                            visited.at<uchar>(ny, nx) = 1;
                            pending.push(cv::Point(nx, ny));
                        }
                    }
                }
            }

            if (area >= minArea) {
                const cv::Rect box(left, top, right - left + 1, bottom - top + 1);
                regions.push_back({box, area});
            }
        }
    }
    return regions;
}

std::vector<Region> growAndMerge(std::vector<Region> regions, int margin,
                                 const cv::Size& imageSize) {
    const cv::Rect image(cv::Point(0, 0), imageSize);
    for (Region& region : regions) {
        const cv::Rect& box = region.box;
        region.box = cv::Rect(box.x - margin, box.y - margin, box.width + 2 * margin,
                              box.height + 2 * margin) & image;
    }

    // A joined box is larger and may overlap any other box, including earlier
    // ones, so the search starts again after every join.
    bool joined = true;
    while (joined) {
        joined = false;
        for (std::size_t i = 0; i < regions.size() && !joined; ++i) {
            for (std::size_t j = i + 1; j < regions.size() && !joined; ++j) {
                if (!(regions[i].box & regions[j].box).empty()) {
                    regions[i].box |= regions[j].box;
                    regions[i].area += regions[j].area;
                    regions.erase(regions.begin() + static_cast<std::ptrdiff_t>(j));
                    joined = true;
                }
            }
        }
    }
    return regions;
}

DetectorSettings tunedSettings(Alignment alignment) {
    DetectorSettings settings;
    settings.alignment = alignment;
    if (alignment != Alignment::Tiles) {
        settings.openingSize = 5;
        settings.minArea = 25;
        settings.boxMargin = alignment == Alignment::None ? 14 : 12;
    }
    return settings;
}

std::vector<Defect> detectDefects(const cv::Mat& reference, const cv::Mat& test,
                                  const DetectorSettings& settings) {
    cv::Mat aligned = reference;
    if (settings.alignment == Alignment::WholeImage) {
        aligned = alignWholeImage(reference, test);
    } else if (settings.alignment == Alignment::Tiles) {
        aligned = alignTiles(reference, test, findShift(reference, test), settings.tileSize,
                             settings.searchRange);
    }

    std::vector<Defect> defects;
    const auto collect = [&](const cv::Mat& difference, bool missing) {
        cv::Mat filtered;
        cv::medianBlur(difference, filtered, settings.medianSize);
        const cv::Mat mask = applyThreshold(filtered, settings.threshold);
        const cv::Mat cleaned = removeThinRegions(mask, settings.openingSize);
        const std::vector<Region> regions = growAndMerge(
            findRegions(cleaned, settings.minArea), settings.boxMargin, difference.size());
        for (const Region& region : regions) {
            defects.push_back({region, missing});
        }
    };

    collect(missingCopper(aligned, test), true);
    collect(extraCopper(aligned, test), false);
    return defects;
}

cv::Mat drawDefects(const cv::Mat& image, const std::vector<Defect>& defects) {
    const cv::Scalar red(0, 0, 255);
    const cv::Scalar blue(255, 0, 0);

    cv::Mat result;
    cv::cvtColor(image, result, cv::COLOR_GRAY2BGR);
    for (const Defect& defect : defects) {
        cv::rectangle(result, defect.region.box, defect.missingCopper ? red : blue, 2);
    }
    return result;
}
