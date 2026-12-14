# Assignment 7 — Clustering and Dimensionality Reduction

**Course:** Machine Learning A · University of Copenhagen

## Overview

This assignment explores unsupervised learning through theoretical questions and empirical experiments with k-means clustering, initialization strategies, principal component analysis (PCA) and the elbow method. The experiments use NumPy, scikit-learn and Matplotlib.

## 1. Conceptual questions

- Distinguish the expected approximation guarantee of k-means++ from a guarantee for every individual run.
- Compare the objectives of PCA and k-means: dimensionality reduction and reconstruction versus partitioning and within-cluster squared distances.

The report also derives the probability distribution for choosing the next k-means++ center in a small six-point example.

## 2. K-means vs. k-means++

The practical experiment uses a 22-point, two-dimensional dataset. Lloyd's algorithm is applied with three clusters under three initialization strategies: specified centers, uniform random initialization and k-means++ initialization. For the latter two, 40 runs are performed using seeds 0–39, and the best observed clustering is selected by minimum inertia (within-cluster sum of squared distances).

Cluster assignments are compared independently of arbitrary cluster numbering using a canonical clustering signature.

| Initialization | Best observed inertia | Runs recovering best observed partition |
| --- | ---: | ---: |
| Specified centers | 142.445769 | — |
| Random | 93.672861 | 15/40 (37.5%) |
| k-means++ | 93.672861 | 34/40 (85%) |

Both randomized methods find the same best observed partition, but k-means++ recovers it more than twice as frequently in this experiment. The specified initialization converges to a higher-cost solution with a singleton outlier cluster. These observations concern this dataset and are not guarantees for every run or dataset.

| Specified initialization | Best random initialization |
| --- | --- |
| ![Specified initial centers](images/kmeans_part2a.png) | ![Best partition from 40 random initializations](images/kmeans_part2b.png) |

## 3. Dimensionality reduction and visualization

A dataset of 4,000 observations with three features is visualized in 3D and projected into two dimensions using PCA. The labels are used only for coloring the plots, not for fitting PCA.

| Component | Explained variance ratio |
| --- | ---: |
| PC1 | 48.24% |
| PC2 | 46.09% |
| **Total** | **94.33%** |

| Original 3D data | Two-dimensional PCA projection |
| --- | --- |
| ![Original 3D data](images/original_3d.png) | ![PCA projection](images/pca_2d.png) |

The PCA projection retains most of the original variance. The assignment also asks for t-SNE experiments and a qualitative comparison (Sections 3.3–3.4); these are not completed in the original submission and are not claimed as implemented here.

## 4. Determining the number of clusters

The elbow method is applied to a separate dataset of 25 two-dimensional observations. K-means inertia is evaluated for `k = 1, ..., 12`, with 40 initializations per configuration using k-means++ and a fixed random seed.

The observed reduction in inertia becomes considerably smaller beyond **k = 4**, motivating the selection of four clusters in this example.

![Elbow method](images/elbow_method.png)

## Implementation

| Material | Link |
| --- | --- |
| Clustering and PCA notebook | [assignment_7.ipynb](assignment_7.ipynb) |
| Clustering dataset | [big-dataset.txt](data/big-dataset.txt) |
| Visualization dataset | [vis-dataset.txt](data/vis-dataset.txt) |
| Elbow-method dataset | [data.txt](data/data.txt) |
| Assignment statement | [assignment.pdf](assignment.pdf) |
| Submitted report | [report.pdf](report.pdf) |

The original notebook, figures, datasets and PDFs are retained unchanged. The numerical results above come from the original saved outputs and report. Course-provided materials should only be redistributed with appropriate permission.

## Reproducing the experiments

From the repository root:

```bash
pip install numpy matplotlib scikit-learn jupyterlab ipykernel
cd assignment-07
jupyter lab
```

Open `assignment_7.ipynb` and execute the cells in order. The notebook expects the three text datasets in the local `data/` directory. Fixed random seeds are used for the randomized clustering experiments. All code cells were checked by executing them in order using scikit-learn 1.8.0; the reported costs, counts and explained variance were reproduced up to floating-point rounding and arbitrary cluster ordering. Results may differ across library versions.

## Technologies

Python · NumPy · scikit-learn · Matplotlib · Jupyter
