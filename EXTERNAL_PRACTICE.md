# External practice: Deep-ML problems × chapters

[Deep-ML](https://www.deep-ml.com/problems) hosts thousands of browser-graded ML coding problems. Its Computer Vision category is mapped below problem by problem: use these problems as extra timed repetitions after a chapter. Numbers are Deep-ML problem IDs (`deep-ml.com/problems/<id>`), as of late 2026.

## Already taught in this book (use for extra reps)
| Deep-ML # | Problem | Chapter |
|---|---|---|
| 70, 82, 237, 2180 | brightness, contrast, RGB→gray, RGB→HSV | 16 |
| 238, 239 | flip, zero padding | 16, 01 |
| 240 | bilinear resizing | 16, 17 |
| 241, 1941 | Sobel; separable Gaussian blur | 16 |
| 1943 | histogram equalization | 16 |
| 2289 | integral image | 06 |
| 791, 1947 | union-find / connected components | 06 |
| 242, 1253 | NMS; IoU anchor matching | 06 |
| 185 | optical-flow error with masks | 16, 29 |
| 713 | PSNR | 16 |
| 1966, 1967 | segmentation metrics; soft Dice | 16, 06 |
| 1962 | sigmoid focal loss | 05 |
| 1838, 1839 | conv as a matrix / transposed conv; dilated + depthwise conv | 09 |
| 1952, 1953 | homography by DLT; inverse-mapping warp | 17 |
| 2016, 499 | holes from forward reprojection; depth reprojection | 17, 18 |
| 1968 | RoIAlign | 16 |
| 1969 | Grad-CAM | 11 |
| 1972 | Swin windows and shifted-window mask | 11 |
| 720, 783, 2671, 2672, 2673, 2676 | ViT encoder, readout, model sizes, position-embedding interpolation, masked patch prediction | 11 |
| 705 | patch embedding + reconstruction | 01, 16 |
| 785, 2637 | CLIP alignment / zero-shot CLIP | 11 |
| 1843 | adaptive instance normalization | 08 |
| 687, 1841 | perceptual distance; style-transfer losses | 21 |
| 724, 712 | FID; FVD | 21 |
| 704, 718 | spatiotemporal VQ video tokenizer | 21, 20 |
| 723, 784 | video frame sampling / temporal aggregation | 23 |
| 1973 | keypoint heatmaps, soft-argmax | 19 |
| 2153, 2154 | Chamfer distance; Kabsch | 18 |

## Not covered here — good additional practice
- **Video generation / world models:** 454 (autoregressive chunk FPS), 455 (context compression ratio), 459 (frame corruption for drift simulation), 689 (pose accuracy), 721 (video quality classifier), 2845 (token flattening orders), 2848 / 2851 (multi-scale residual tokenizer), 2842 (position grids for mixed aspect ratios), 793 (aspect-ratio tiling)
- **Classical vision & geometry:** 1951 (pinhole projection), 1954 (RANSAC homography), 1955 (triangulation), 1956 (fundamental matrix), 1957 (stereo block matching), 1958 (Lucas–Kanade), 1945 (Canny), 1946 (Harris), 1948 (HOG), 1944 (morphology), 1942 (pyramids)
- **Detection / segmentation:** 1961 (anchors), 1963 (GIoU/DIoU/CIoU), 1964 (Hungarian matching), 1965 (Soft-NMS), 1395 (mAP), 1413 (FPN), 2596–2600 (U-Net details), 2695–2700 (promptable segmentation)
- **Augmentation / architecture:** 1970 (Mixup & CutMix), 2601 (elastic deformation), 191 / 2034 (PCA color augmentation), 2463 (spatial pyramid pooling), 1971 (inverted residual + squeeze-excitation)

**Difficulty labels** on external sites don't track interview difficulty well. Choose problems by topic. After each one, add a follow-up yourself before moving on: batch it, mask it, make it differentiable, or handle an edge case.
