# Assignment 2 — Preprocessing and Concentration Inequalities

**Course:** Machine Learning A · University of Copenhagen  
**Grade:** 73/75

## Overview

This assignment explores the mathematical foundations of data preprocessing, regularization and probabilistic generalization bounds. It combines theoretical derivations with a Monte Carlo simulation comparing empirical tail probabilities against Markov’s, Chebyshev’s and Hoeffding’s inequalities.

## 1. Preprocessing

- **Feature scaling:** analysis of how changing the units of a feature affects Euclidean distances and nearest-neighbor predictions.
- **Input centering:** derivation of the centering operator in matrix form and proof of the rank bound of the centered data matrix.
- **Input whitening:** analysis of variance, covariance and correlated input representations, including their effect on the weights required to represent a linear target under an L2 regularization constraint.

**Key finding:** Feature scaling can change the predictions of distance-based algorithms, and strongly correlated inputs can require increasingly large weights to represent the same target function.

## 2. Hoeffding’s bound

A one-sided concentration bound is derived for the sum of 100 independent and identically distributed bounded random variables. The derivation illustrates how the range of the variables and the deviation from their expected sum determine the upper bound on the tail probability.

## 3. Empirical evaluation of concentration inequalities

A NumPy-based Monte Carlo experiment generates **1,000,000 repetitions** of 20 independent Bernoulli random variables with success probability `p = 0.35` (20 million draws in total).

- Compute the empirical mean for each repetition and estimate upper-tail frequencies for thresholds from 0.50 to 1.00 in increments of 0.05.
- Compute Markov, Chebyshev and one-sided Hoeffding bounds for the same thresholds.
- Compare empirical and theoretical results using Matplotlib.
- Derive exact binomial tail probabilities for two extreme thresholds in the accompanying report.

![Empirical frequencies and concentration bounds](images/concentration-bounds.png)

| Threshold | Exact tail probability (rounded) |
| --- | ---: |
| 0.95 | 2.90 × 10⁻⁸ |
| 1.00 | 7.61 × 10⁻¹⁰ |

**Key finding:** For the thresholds considered in this experiment, Hoeffding’s inequality provides the tightest of the three bounds. Zero observed occurrences in a finite simulation do not imply that the true probability is zero.

## Implementation

| Material | Link |
| --- | --- |
| Concentration inequalities notebook | [exercise_3.ipynb](exercise_3/exercise_3.ipynb) |
| Assignment statement | [assignment.pdf](assignment.pdf) |
| Submitted report | [report.pdf](report.pdf) |

The notebook implements the simulation and visualization for Exercise 3a. The theoretical derivations and exact binomial probabilities are presented in the report. The optional exercises are not included among the submitted solutions.

## Reproducing the experiments

Install the dependencies from the [repository requirements](../requirements.txt), launch JupyterLab and run the notebook using the corresponding Python kernel. No external dataset is required: the Bernoulli samples are generated within the notebook.

The original notebook does not set a random seed, so empirical frequencies may vary slightly between runs. The theoretical bounds remain unchanged. The displayed figure is extracted from the original saved notebook output.

## Technologies

Python · NumPy · Matplotlib · Jupyter
