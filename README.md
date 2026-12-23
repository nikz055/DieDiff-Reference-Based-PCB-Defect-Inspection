![DieDiff: reference, test board, difference and detected defects](docs/banner.png)

# DieDiff: Reference-Based PCB Defect Inspection

DieDiff compares an image of a circuit board with an image of a defect-free
reference board and draws a box around every possible defect. It uses classical
image processing only, so each step can be inspected and explained.

On the 500 test boards of the DeepPCB dataset it finds **97.2% of the labelled
defects** with a precision of 87.1% (**F1 0.918**), in about 23 ms per board on one
CPU thread.

## Problem

Printed circuit boards can leave production with broken tracks, unwanted
connections, or missing and extra copper. Manual inspection is slow and
inconsistent. If a good reference exists, a defect is a meaningful difference from
it. The difficulty is the word *meaningful*: a small misalignment also changes
thousands of pixels along copper edges.

The same principle, applied to neighbouring dies on a wafer, is called die-to-die
inspection in semiconductor manufacturing.

## Pipeline

```mermaid
flowchart LR
    R[Reference] --> A
    T[Test image] --> A[Align whole image<br/>phase correlation]
    A --> B[Align 80 x 80 tiles<br/>block matching]
    B --> C[Subtract<br/>missing and extra copper]
    C --> D[Median filter<br/>and threshold]
    D --> E[Opening<br/>removes thin edges]
    E --> F[Connected components]
    F --> G[Grow and join boxes]
    G --> H[Defects]
```

| Step | Why it is there |
|---|---|
| Whole-image alignment | Finds one shift for the board from the phase of the Fourier spectra |
| Tile alignment | Different parts of a board can be shifted by different amounts |
| Two subtractions | Separates missing copper from extra copper |
| Median filter, threshold | Removes specks and turns the difference into a mask |
| Morphological opening | Removes thin lines left along copper edges, keeps solid defects |
| Connected components | Groups touching pixels into regions |
| Growing and joining boxes | Joins fragments and matches the spacing used by the labels |

The pixel difference, threshold, connected components, tile search and IoU matching
are written by hand. Where OpenCV has an equivalent function, tests compare the two.

## Results

A detection is correct when its IoU with a labelled defect is above 0.33, the limit
used by the DeepPCB benchmark. The defect type is not predicted. All settings were
chosen on the 1,000 training boards, and the test boards were scored once per method.

| Alignment | Precision | Recall | F1 |
|---|---|---|---|
| None (baseline) | 0.905 | 0.826 | 0.864 |
| Whole image | 0.907 | 0.818 | 0.860 |
| **Tiles** | **0.871** | **0.972** | **0.918** |

The gain of tiles over the baseline is 0.055 (95% interval 0.037 to 0.073).
Better alignment leaves thinner edge lines, which allows gentler cleaning, so small
defects survive.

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

The tile search stops counting as soon as a position has lost. This did not change any
detection on the 1,500 boards.

### Limitations

- Tile alignment misses fewer defects than the baseline (88 instead of 547) but raises
  more false alarms (454 instead of 271).
- 376 of the 454 false alarms are on four board designs that do not appear in the
  training set. F1 is 0.913 on those designs and 0.931 on the others.
- F1 on the training boards is 0.974, so the settings fit those boards better than new
  ones.
- Rotation is only tolerated up to about 0.5 degrees. On 200 training boards F1 fell
  from 0.977 to 0.932 at 0.5 degrees and to 0.593 at 1 degree.
- DeepPCB images are almost purely black and white. Photographs with uneven lighting
  have not been tested.

## Build and run

Requires a C++17 compiler, CMake 3.16+ and OpenCV 4 (`libopencv-dev` on Ubuntu).

```sh
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

Try it on the generated board from the banner, which has six planted defects and is
moved and rotated slightly:

```sh
./build/detect_defects demo/reference.png demo/test.png output/demo
```

This lists the defects and saves `output/demo/result.png`, with missing copper boxed in
red and extra copper in blue.

| Program | Purpose |
|---|---|
| `detect_defects <reference> <test> <output directory>` | List possible defects and save `result.png` |
| `evaluate_dataset <PCBData directory> <split file> <none, whole or tiles> <threads> [per-board csv]` | Score the detector, for example with `test.txt tiles 8` |
| `benchmark <PCBData directory> <split file> <number of boards>` | Time every stage on one thread |
| `compare_images <reference> <test> <output directory>` | Count changed pixels, save `difference.png` and `polarity.png` |
| `image_info <image>` | Print image size, type, memory layout and pixel statistics |
| `make_demo_board <output directory>` | Draw the demo reference and test images |

Add `-DCMAKE_BUILD_TYPE=Debug -DDIEDIFF_SANITIZE=ON` to the first command to
build with AddressSanitizer and UBSan.

## Concepts covered

| Phase | Concepts |
|---|---|
| Foundations | CMake, `cv::Mat` memory layout, GDB, AddressSanitizer |
| Comparison | Pixel arithmetic, saturation, missing and extra copper |
| Detection | Median filter, thresholding, morphology, connected components |
| Evaluation | IoU, matching, precision, recall, F1, training and test split |
| Alignment | Phase correlation, block matching, stress tests |
| Performance | Stage timing, early termination, threads, ThreadSanitizer |

## Dataset

[DeepPCB](https://github.com/tangsanli5201/DeepPCB): 1,500 pairs of reference and
test images with six labelled defect types. Its README limits use to research, so
the data is not included here. To reproduce the results, clone it and pass its
`PCBData` directory to `evaluate_dataset`.
