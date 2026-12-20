# Coverage: common ML coding question types × chapters

This table groups the question types that appear most often in public ML-coding question collections and interview write-ups, and shows where the book covers each one.
Public collections consulted:
- [AIMLInterviews (ML coding)](https://github.com/alirezadir/AIMLInterviews/blob/main/src/MLC/ml-coding.md)
- [TorchLeet](https://github.com/Exorust/TorchLeet)
- [TorchCode](https://github.com/duoan/TorchCode)
- [Deep-ML](https://www.deep-ml.com/problems)
- [tensortonic: 20 ML coding questions](https://www.tensortonic.com/guides/ml-coding-interview-questions)
- [Tensor Puzzles](https://github.com/srush/Tensor-Puzzles)

✅ = full exercises + tests · ◐ = concepts / partial · — = intentionally out of scope

## A. Tensors, numerics, normalization
| Question type | Chapter |
|---|---|
| broadcasting, reductions, reshape/permute, einsum, gather/scatter | ✅ 01, 02 |
| stable softmax / log-softmax / logsumexp / cross-entropy / BCE | ✅ 03 |
| variance, Welford, parallel merge of statistics | ✅ 03, 07 |
| **BatchNorm forward + backward by hand**, running stats, variants | ✅ 07 |
| LayerNorm / RMSNorm / GroupNorm / AdaLN, LayerNorm backward | ✅ 08 |

## B. Learning machinery
| Question type | Chapter |
|---|---|
| MLP forward + backward in NumPy, gradient checking | ✅ 04 |
| minimal reverse-mode autograd engine | ✅ 14 |
| SGD / momentum / Adam / AdamW, gradient clipping, dropout, init | ✅ 04 |
| training loop bugs | ✅ 04, 28 |
| linear / ridge / lasso regression, logistic regression | ✅ 05 |
| decision trees, random forests, gradient boosting, Naive Bayes | ✅ 05 |
| focal loss, class imbalance, K-fold | ✅ 05 |
| k-means, kNN, PCA, ROC-AUC, metrics, reservoir sampling | ✅ 06 |

## C. Attention, language models, serving
| Question type | Chapter |
|---|---|
| scaled dot-product attention, causal / padding masks | ✅ 10 |
| multi-head attention, transformer block, GQA, RoPE | ✅ 10 |
| KV cache, incremental decoding | ✅ 10, 13 |
| FlashAttention-style online softmax, attention backward | ✅ 10 |
| **build and train a small GPT**, batched left-padded generation | ✅ 13 |
| temperature / top-k / top-p / min-p, beam search with probabilities | ✅ 14, 20 |
| BPE tokenizer, speculative decoding, MoE, int8 quantization | ✅ 14 |
| continuous batching, paged KV cache, prefix caching | ✅ 15 |
| RNN / LSTM, linear-RNN scan, selective state-space models | ✅ 12 |
| TF-IDF and cosine top-k retrieval | ✅ 12 |
| LoRA, contrastive (CLIP / SigLIP) losses, knowledge distillation | ✅ 11 |
| DPO / PPO / GRPO losses, debugging an RL fine-tuning loop | ✅ 23 |

## D. Vision, video, geometry, generative models
| Question type | Chapter |
|---|---|
| conv2d from scratch, im2col, transposed conv, pooling, causal 3D conv | ✅ 09 |
| bilinear sampling, grid_sample, optical-flow warp, ROI Align, filters, PSNR/SSIM | ✅ 16 |
| **rotate an image by an arbitrary angle**, homography, resize | ✅ 17 |
| IoU, NMS | ✅ 06 |
| ViT, MAE masking, Swin windows, DiT, space-time attention, Grad-CAM | ✅ 11 |
| point clouds, rotations, Kabsch, skinning, splines, ODEs, rendering, differentiable physics | ✅ 18 |
| **histogram → differentiable loss**, KDE, Wasserstein, MMD, heatmaps / soft-argmax | ✅ 19 |
| DDPM / DDIM / CFG / v-prediction / flow matching, video world-model rollouts | ✅ 20 |
| VAE, VQ-VAE, GAN losses, gradient penalty, FID / KID, perceptual losses, distillation | ✅ 21 |
| train a diffusion model, inpainting, score distillation | ✅ 22 |

## E. Scale, evaluation, practical engineering
| Question type | Chapter |
|---|---|
| data loading, mixed precision, checkpointing, data / tensor / FSDP parallel simulation | ✅ 23 |
| pass@k, perplexity, bootstrap CIs, calibration, preference ratings | ✅ 24 |
| in-memory database with TTL / versions / transactions, LRU, bank system | ✅ 25 |
| concurrent crawler, rate limiter, request batcher, producer–consumer | ✅ 26 |
| resumable iterators, spreadsheet evaluation, parsers, path resolution, scheduling | ✅ 27 |
| Triton / CUDA kernels, ring attention | ◐ concepts in 14–15 |
| LeetCode-style data structures and algorithms | — (use a dedicated resource) |
