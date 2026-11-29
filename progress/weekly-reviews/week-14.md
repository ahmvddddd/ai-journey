# Week 14 Reflection Report — Convolutional Neural Networks & Image Classification

## 1. Weekly Overview & Objectives

* **Focus Area:** Digital Image Tensor Layouts (`NCHW` vs. `HWC`), 2D Convolution (`nn.Conv2d`), Spatial Pooling (`nn.MaxPool2d`, `nn.AvgPool2d`, `nn.AdaptiveAvgPool2d`), Modular CNN Architecture (`SimpleCNN`), Multi-Class Classification (`nn.CrossEntropyLoss`), and Controlled Regularization Improvements (`ImprovedCNN`)

* **Total Time Spent:** 12.0 hours

* **Status:** Complete

### Key Deliverables Completed

* [x] **Day 92 — Digital Image Representation & Tensor Layouts:** Implemented `uint8_rgb_to_chw_float` and `normalize_chw` to convert `uint8` channel-last (`HWC`/`BHWC`) arrays into contiguous `torch.float32` channel-first (`CHW`/`NCHW`) tensors scaled to `[0.0, 1.0]` and standardized per channel across grayscale `(1, 28, 28)` and batched RGB `(16, 3, 64, 64)` tensors

* [x] **Day 93 — 2D Convolution & Spatial Geometry:** Built `expected_spatial_dim` to verify output heights and widths across same-resolution (`kernel_size=3, padding=1, stride=1` yielding `(8, 16, 32, 32)`) and downsampling (`stride=2` yielding `(8, 32, 16, 16)`) convolutions, auditing parameter sharing (`448` parameters for `3 -> 16` channels)

* [x] **Day 94 — Spatial Pooling & Receptive Field Expansion:** Verified `nn.MaxPool2d`, `nn.AvgPool2d`, and `nn.AdaptiveAvgPool2d((1, 1))` with `0` learnable parameters on deterministic $4 \times 4$ grids (`[[7., 8.], [4., 9.]]` max vs. `[[4.0, 5.0], [1.75, 4.75]]` average) and traced feature map compression from `(8, 32, 16, 16)` to flattened `(8, 32)`

* [x] **Day 95 — Modular CNN Architecture (`SimpleCNN`):** Designed a two-stage `nn.Module` pairing stacked `Conv2d -> ReLU -> MaxPool2d` feature extraction with dynamic spatial tracking (`flattened_dim = prev_c * spatial * spatial`) and a raw-logits classifier head (`356,810` trainable parameters on `3x32x32` inputs)
* [x] **Day 96 — End-to-End Multi-Class Image Classifier:** Built `SyntheticPatternImageDataset` (`600` train, `200` val samples across 4 visual pattern classes) and sample-weighted `train_epoch` / `eval_epoch` routines using `nn.CrossEntropyLoss()`, `torch.long` targets, and `logits.argmax(dim=1)` predictions (`100.00%` validation accuracy by Epoch 1)
* [x] **Day 97 — Controlled CNN Improvements & Regularization:** Implemented `ImprovedCNN` (`Conv2d(..., bias=False) -> BatchNorm2d -> ReLU -> MaxPool2d` + `AdaptiveAvgPool2d((1, 1))`), training-only `AugmentedImageDataset` transforms, and `ReduceLROnPlateau` scheduling, cutting model parameters by `73.2%` (`89,444` to `23,956` parameters) while maintaining `100.00%` best validation accuracy

## 2. Technical Mastery & Code Benchmarks

### Spatial Tensor Hygiene & Convolution Geometry

* Prevented channel-scrambling bugs by explicitly permuting image loader arrays from `(N, H, W, C)` to PyTorch's `(N, C, H, W)` convention and applying two-stage scaling (`x / 255.0` followed by per-channel `(x - mean) / std` broadcasting via `.view(-1, 1, 1)`).
* Mastered the spatial output formula $H_{\text{out}} = \lfloor \frac{H_{\text{in}} + 2P - K}{S} \rfloor + 1$, confirming how `padding=1` with $3 \times 3$ (`stride=1`) kernels centers edge/corner pixels while preserving spatial resolution, and how weight sharing keeps convolutional parameter counts independent of image height and width.

### Feature Hierarchy, Logits Stability & Global Average Pooling

* Balanced compute budgets across network depth by doubling `out_channels` as `MaxPool2d(2, 2)` halves spatial height and width ($4\times$ spatial area reduction per stage), expanding semantic capacity without blowing up activation memory.
* Returned unnormalized raw logits from final `nn.Linear` heads so `nn.CrossEntropyLoss()` can execute numerically stable log-sum-exp fusion directly against `torch.int64` (`torch.long`) class indices without double-softmax distortion.

### Normalization, Augmentation Discipline & Parameter Compression

* Eliminated redundant convolutional bias parameters (`bias=False`) immediately preceding `nn.BatchNorm2d`, as batch mean subtraction cancels constant channel offsets prior to learnable affine rescaling ($\gamma \hat{x} + \beta$).
* Replaced large flattened dense heads with `nn.AdaptiveAvgPool2d((1, 1))` and enforced strict separation between stochastic training augmentations (horizontal flips, spatial roll shifts, Gaussian jitter) and deterministic validation evaluation.

## 3. Implementation Synthesis: End-to-End Convolutional Image Classification Pipeline (Days 92–97)

* **Problem Domain:** Engineering a modular, parameter-efficient PyTorch computer vision workflow—from raw pixel layout conversion and spatial feature extraction through multi-class cross-entropy training, training-only data augmentation, and architectural ablation benchmarking.

* **Vectorized Pipeline:**

  1. **Tensor Layout & Normalization (`day-92-image-representation.ipynb`):** Converted raw `uint8` arrays into standardized `float32` `(N, C, H, W)` tensors aligned with PyTorch 2D spatial layers.
  2. **Spatial Primitives (`day-93-convolution.ipynb` & `day-94-pooling.ipynb`):** Validated `nn.Conv2d` kernel/padding/stride transformations and zero-parameter `nn.MaxPool2d` / `nn.AdaptiveAvgPool2d` spatial compression.
  3. **Baseline Architecture & Training Loop (`day-95-CNN-architecture.ipynb` & `day-96-image-classifier.ipynb`):** Instantiated `SimpleCNN` (`89,444` parameters for `(16, 32, 64)` channels) and trained with `Adam(lr=3e-3, weight_decay=1e-4)` and `nn.CrossEntropyLoss()` across `600` training and `200` validation images (`Val Loss: 0.0000`, `Val Acc: 100.00%`).
  4. **Regularized Architecture & Controlled Benchmark (`day-97-improved-model.ipynb`):** Upgraded to `ImprovedCNN` with `BatchNorm2d`, Global Average Pooling, `AugmentedImageDataset` (`augment=True` on train only), and `ReduceLROnPlateau`, achieving `100.00%` validation accuracy (`Val Loss: 0.0004`) with `23,956` parameters.

## 4. Key Takeaways & Adjustments for Week 15

* **Focus Area:** Transfer Learning, Pretrained Vision Backbones (`torchvision.models`), Fine-Tuning Strategies & Computer Vision Diagnostics
* **Objectives:** Transition from custom small-scale CNNs trained from scratch to pretrained convolutional architectures, applying feature extraction vs. fine-tuning workflows, confusion matrix / per-class error analysis, and checkpointing best practices.
* **Next Steps:** Load pretrained vision backbones, freeze and unfreeze layer groups with differential learning rates, evaluate per-class precision/recall on multi-class image datasets, and prepare for the Day 105 PyTorch milestone assessment.