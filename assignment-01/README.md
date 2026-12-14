# Assignment 1 — K-Nearest Neighbors and Regression

**Course:** Machine Learning A · University of Copenhagen  
**Grade:** 96/100

## Overview

This assignment explores the fundamentals of supervised learning through a theoretical problem formulation, a vectorized implementation of K-Nearest Neighbors (KNN) for handwritten digit classification, and least-squares regression with nonlinear transformations.

Both learning algorithms are implemented from scratch in Python using NumPy for numerical operations and Matplotlib for visualization.

## 1. Machine learning problem formulation

A hypothetical student-grade prediction problem is formulated in terms of features, label space, an ordinal loss function, standardized distances, empirical risk and potential distribution shifts after deployment.

## 2. Handwritten digit classification

A binary KNN classifier is implemented using a subset of MNIST containing 1,877 images of digits 5 and 6, each represented by 784 pixel features.

- Vectorized computation of squared Euclidean distances.
- Neighbor sorting and cumulative voting to evaluate all values of `K` in one pass, without explicit loops in the core classifier.
- Evaluation over five validation sets for each validation-set size (`n = 10, 20, 40, 80`), with 50 training examples and `K = 1, ..., 50`.
- Analysis of the variance of validation error across validation sets.

| Validation error (n = 80) | Variance across validation sets |
| --- | --- |
| ![Validation error](images/knn-validation-error.png) | ![Validation variance](images/knn-validation-variance.png) |

**Key finding:** Larger validation sets generally produce more stable error estimates. In this experiment, large values of `K` tend to increase classification error as predictions become dominated by the majority training class.

## 3. Regression and nonlinear transformations

Least-squares regression is implemented using the Moore–Penrose pseudoinverse. The experiments model the relationship between fish age and PCB concentration using two exponential models obtained by transforming the input and/or target variables.

| Model | Training MSE | Training R² |
| --- | ---: | ---: |
| `exp(ax + b)` | 34.836 | 0.357 |
| `exp(a√x + b)` | 28.084 | 0.482 |

Both metrics above are calculated on the original PCB concentration scale, as in the submitted notebook. The figures display log-transformed concentrations. The square-root input transformation improves the in-sample fit; these metrics do not establish out-of-sample performance.

| Original input | Square-root input transformation |
| --- | --- |
| ![Regression](images/regression-original-input.png) | ![Transformed regression](images/regression-transformed-input.png) |

## Implementation

| Material | Link |
| --- | --- |
| KNN notebook | [exercise_2.ipynb](exercise_2/exercise_2.ipynb) |
| Regression notebook | [exercise_3.ipynb](exercise_3/exercise_3.ipynb) |
| Assignment statement | [assignment.pdf](assignment.pdf) |
| Submitted report | [report.pdf](report.pdf) |

The original report is preserved as submitted. The regression results above follow the notebook outputs; the report contains a minor inconsistency about the scale used to compute R² for the second model.

## Reproducing the experiments

Install the dependencies from the [repository requirements](../requirements.txt), launch JupyterLab and run each notebook from its own directory. The private working copy contains the data files at the relative paths expected by the notebooks. The optional corrupted MNIST datasets are supplied course materials and are not used in the submitted experiments.

## Technologies

Python · NumPy · Matplotlib · Jupyter
