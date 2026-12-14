# Assignment 5 — Statistical Learning Theory and Convolutional Neural Networks

**Course:** Machine Learning A · University of Copenhagen

## Overview

This assignment combines theoretical questions on statistical learning and generalization with practical computer vision exercises in PyTorch. The practical work implements Sobel edge detection, defines a convolutional neural network (CNN) for traffic-sign recognition, and extends a training-time image augmentation pipeline.

## 1. Statistical learning theory

- Construct an example of dependent Bernoulli variables whose empirical mean does not converge to the population mean.
- Interpret confidence intervals and preserve confidence guarantees when rounding interval endpoints.
- Derive a corrected Hoeffding-based generalization bound when the range of the loss function changes.

The mathematical derivations are available in the accompanying report.

## 2. Sobel edge detection

Implement horizontal and vertical Sobel filters using a single `torch.nn.Conv2d` layer with two fixed 3 × 3 kernels, without learning the filter weights. Combine the two feature maps using the Euclidean gradient magnitude. Compare PyTorch's cross-correlation operation with mathematical convolution by flipping both kernels.

| Horizontal response | Vertical response | Gradient magnitude |
| :---: | :---: | :---: |
| ![Horizontal response](images/Gx.png) | ![Vertical response](images/Gy.png) | ![Gradient magnitude](images/G.png) |

Flipping the kernels reverses the signs of the directional responses but leaves the combined gradient magnitude unchanged.

| Flipped horizontal kernel | Flipped vertical kernel | Gradient magnitude |
| :---: | :---: | :---: |
| ![Flipped horizontal response](images/Gx_real_convolution.png) | ![Flipped vertical response](images/Gy_real_convolution.png) | ![Convolution magnitude](images/G_real_convolution.png) |

## 3. Traffic-sign classification with a CNN

The practical exercise uses the German Traffic Sign Recognition Benchmark (GTSRB), with 43 output classes. The supplied notebook records 39,209 training images. The CNN is implemented as a PyTorch `nn.Module`, following the architecture specified in the assignment.

| Layer | Output shape (excluding batch dimension) |
| --- | --- |
| RGB input | 3 × 28 × 28 |
| Conv2d (64 filters, 5 × 5), ELU | 64 × 24 × 24 |
| MaxPool2d (2 × 2) | 64 × 12 × 12 |
| Conv2d (64 filters, 5 × 5), ELU | 64 × 8 × 8 |
| MaxPool2d (2 × 2) | 64 × 4 × 4 |
| Flatten | 1,024 |
| Fully connected | 43 logits |

The provided training workflow uses cross-entropy loss, Adam (`lr=0.001`, `eps=0.1`), mini-batches of 128 images, four data-loading workers and optional CUDA acceleration.

### Data augmentation

The course-provided dataset class performs image resizing, random rotations, random cropping, brightness/contrast changes and label-dependent horizontal flipping. The test transformation uses center cropping instead of random augmentation.

Two additional training-time transformations were implemented in `GTSRBTrafficSigns.py`:

- Random sharpness adjustment (`sharpness_factor=1.5`, `p=0.5`).
- Random scaling between 90% and 110% of the original size.

### Recorded training results

The saved notebook shows a CPU training run with the reported average mini-batch-interval loss decreasing from 3.606 (epoch 1, batch 100) to 0.421 (epoch 33, batch 100). The run was interrupted at that point, before the configured 200 epochs completed. The test-evaluation and model-saving cells have no recorded execution, so no final test accuracy or trained checkpoint is claimed.

## Implementation

| Material | Link |
| --- | --- |
| Sobel filter implementation | [exercise4_1.ipynb](exercise_4_1/exercise4_1.ipynb) |
| Course reference on 2D convolutions | [Torch 2D convolutions.ipynb](exercise_4_1/Torch%202D%20convolutions.ipynb) |
| Traffic-sign CNN (completed model definition in course template) | [Torch_Traffic_Signs_Basic_Template.ipynb](exercise_4_2_3/Torch_Traffic_Signs_Basic_Template.ipynb) |
| Dataset and augmentation implementation | [GTSRBTrafficSigns.py](exercise_4_2_3/GTSRBTrafficSigns.py) |
| Assignment statement | [assignment.pdf](assignment.pdf) |
| Submitted report | [report.pdf](report.pdf) |

The separately supplied [logistic regression notebook](supplementary/Logistic%20Regression%20PyTorch%20Assignment.ipynb) is retained as supplementary material. It is an incomplete course template with missing PyTorch definitions and saved errors, not a completed Assignment 5 exercise.

## Reproducing the experiments

Install Python dependencies (including a compatible pair of PyTorch and torchvision versions for your platform):

```bash
pip install torch torchvision numpy matplotlib scikit-learn jupyterlab
```

For the Sobel exercise, start Jupyter in `assignment-05/exercise_4_1/` and run `exercise4_1.ipynb`. The original `ML.jpg` input is included; the notebook also generates this image itself.

For traffic-sign classification, place the course-supplied GTSRB folder in `assignment-05/exercise_4_2_3/`, next to the notebook and Python module:

```text
exercise_4_2_3/
├── Torch_Traffic_Signs_Basic_Template.ipynb
├── GTSRBTrafficSigns.py
└── GTSRB/
    ├── train/
    │   └── <class directories>/
    └── test/
        └── <class directories>/
```

The dataset is not included in this repository. Preserve the course dataset's original class-directory structure (compatible with `torchvision.datasets.ImageFolder`). The loader uses `root='./'` and attempts to download and extract the course archive automatically if the expected split directory is missing. Its configured source is `https://sid.erda.dk/share_redirect/EB0rrpZwuI`; availability has not been tested. A local `.gitignore` excludes the dataset, downloaded archive and generated model checkpoint.

From the repository root:

```bash
cd assignment-05/exercise_4_2_3
jupyter lab
```

Open the traffic-sign notebook and run its cells from this working directory. A CUDA-capable GPU is recommended for the full training run; CPU execution can be slow. The original source and saved outputs are preserved unchanged. The full training and test evaluation have not been rerun as part of packaging.

## Technologies

Python · PyTorch · torchvision · NumPy · Matplotlib · Jupyter

## Attribution

Assignment statement and teaching templates: University of Copenhagen course materials (Christian Igel and co-authors). The GTSRB benchmark is described in Stallkamp et al., *Neural Networks* 32, 323–332 (2012). This private coursework archive includes original course materials and submitted work; confirm publication permissions before making it public.
