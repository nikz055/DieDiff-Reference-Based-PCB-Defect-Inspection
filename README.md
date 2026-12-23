# DieDiff: Reference-Based PCB Defect Inspection

## Problem

Printed circuit boards can leave production with broken tracks, unwanted
connections, or missing and extra copper. Manual inspection is slow and
inconsistent. Given an image of a defect-free board, DieDiff aims to find and
locate the defects in an image of a board under test.

## Approach

The test image is aligned with the reference, the two are compared, and the
differences that remain after noise removal are reported as bounding boxes. This
is the principle behind die-to-die comparison in semiconductor inspection. Only
classical image processing is used, so every step can be inspected and explained.

## Status

| Phase | Concepts | State |
|---|---|---|
| 0. Foundations | CMake, `cv::Mat` memory layout, GDB, AddressSanitizer | Done |
| 1. Comparison | Pixel arithmetic, absolute difference, polarity | Done |
| 2. Detection | Median filter, thresholding, morphology, connected components | Done |
| 3. Evaluation | IoU, precision, recall, F1 | Done |
| 4. Registration | Phase correlation, tile-wise block matching, stress tests | Done |
| 5. Performance | Stage timing, early termination, threads, GDB, ThreadSanitizer | Done |
| 6. Final report | Results and failure analysis | Planned |

The detector reports possible defects as bounding boxes, labelled as missing or
extra copper. The reference is aligned to the test image before the comparison,
first as a whole and then in tiles of 80 x 80 pixels.

## Results

Measured on the 500 DeepPCB test boards. A detection is correct when its IoU with a
labelled defect is above 0.33. The defect type is not predicted. Settings were chosen
on the 1,000 training boards only.

| Alignment | Precision | Recall | F1 |
|---|---|---|---|
| None (baseline) | 0.905 | 0.826 | 0.864 |
| Whole image | 0.907 | 0.818 | 0.860 |
| **Tiles** | **0.871** | **0.972** | **0.918** |

Each row uses the settings that gave the best F1 on the training boards for that
alignment. The gain of tiles over the baseline is 0.055 (95% interval 0.037 to 0.073).

| Defect type | Recall, no alignment | Recall, tiles |
|---|---|---|
| Spurious copper | 0.968 | 0.994 |
| Short | 0.893 | 0.977 |
| Spur | 0.874 | 0.971 |
| Pin-hole | 0.783 | 0.970 |
| Open | 0.809 | 0.968 |
| Mousebite | 0.672 | 0.957 |

### Speed

Measured on an Intel i5-10300H (4 cores, 8 threads).

| Measurement | Result |
|---|---|
| Detector, one board, one thread | 23 ms (40 ms before the tile search was optimised) |
| 500 boards including loading, 1 thread | 14.1 s |
| 500 boards including loading, 8 threads | 4.7 s |

The optimisation did not change any detection on the 1,500 boards.

### Limitations

- Missed defects fell from 547 to 88, but false alarms rose from 271 to 454. Most of
  them (376) are on four board designs that do not appear in the training set: F1 is
  0.913 on those designs and 0.931 on the others.
- Rotation is only tolerated up to about 0.5 degrees. On 200 training boards F1 fell
  from 0.977 to 0.932 at 0.5 degrees and to 0.593 at 1 degree.

## Build and run

Requires a C++17 compiler, CMake 3.16+ and OpenCV 4 (`libopencv-dev` on Ubuntu).

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

| Program | Purpose |
|---|---|
| `image_info <image>` | Print image size, type, memory layout and pixel statistics |
| `compare_images <reference> <test> <output directory>` | Count changed pixels, save `difference.png` and `polarity.png` |
| `detect_defects <reference> <test> <output directory>` | List possible defects and save `result.png` |
| `evaluate_dataset <PCBData directory> <split file> <none, whole or tiles> <threads> [per-board csv]` | Score the detector, for example with `test.txt tiles 8` |
| `benchmark <PCBData directory> <split file> <number of boards>` | Time every stage on one thread |

In `polarity.png`, missing copper is red and extra copper is cyan. In
`result.png`, missing copper is boxed in red and extra copper in blue.

Add `-DCMAKE_BUILD_TYPE=Debug -DDIEDIFF_SANITIZE=ON` to the first command to
build with AddressSanitizer and UBSan.

## Dataset

[DeepPCB](https://github.com/tangsanli5201/DeepPCB): 1,500 pairs of reference and
test images with six labelled defect types. Its README limits use to research, so
the data is not included here.
