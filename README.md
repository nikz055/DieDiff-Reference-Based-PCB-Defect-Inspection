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
| 4. Registration | Fourier transform, phase correlation, ECC | Planned |
| 5. Performance | Profiling, optimisation | Planned |
| 6. Final report | Results and failure analysis | Planned |

The detector reports possible defects as bounding boxes, labelled as missing or
extra copper. It does not correct misalignment yet, so shifted images cause false
alarms.

## Results

Measured on the 500 DeepPCB test boards. A detection is correct when its IoU with a
labelled defect is above 0.33. The defect type is not predicted. Settings were chosen
on the 1,000 training boards only.

| Precision | Recall | F1 |
|---|---|---|
| 0.905 | 0.826 | 0.864 |

| Defect type | Recall |
|---|---|
| Spurious copper | 0.968 |
| Short | 0.893 |
| Spur | 0.874 |
| Open | 0.809 |
| Pin-hole | 0.783 |
| Mousebite | 0.672 |

On the training boards, 62% of false alarms come from the 9% of boards that are
shifted by two or more pixels.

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
| `evaluate_dataset <PCBData directory> <split file> [per-board csv]` | Score the detector, for example with `test.txt` |

In `polarity.png`, missing copper is red and extra copper is cyan. In
`result.png`, missing copper is boxed in red and extra copper in blue.

Add `-DCMAKE_BUILD_TYPE=Debug -DDIEDIFF_SANITIZE=ON` to the first command to
build with AddressSanitizer and UBSan.

## Dataset

[DeepPCB](https://github.com/tangsanli5201/DeepPCB): 1,500 pairs of reference and
test images with six labelled defect types. Its README limits use to research, so
the data is not included here.
