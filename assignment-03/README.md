# Assignment 3 — Optimal Classification, Logistic Regression and Sleep Staging

**Course:** Machine Learning A · University of Copenhagen  
**Grade:** 100/100

## Overview

This assignment combines theoretical analysis of optimal classification and logistic regression with an empirical comparison of supervised learning algorithms for five-class sleep-stage classification. The practical exercise covers data loading, preprocessing, model training, hyperparameter selection and evaluation on a held-out test set.

## 1. Optimal classification

- Derive the optimal deterministic classification rule under the 0–1 loss.
- Compute the expected risk of a classifier that samples predictions from the conditional label distribution.
- Establish a lower bound on the risk of any randomized classifier in the given example.

The optimal deterministic classifier achieves an expected loss of 0.10, compared with 0.16 for the conditional-distribution sampling classifier in this example.

## 2. Logistic regression

- Derive the equivalence between negative log-likelihood and binary cross-entropy.
- Derive the gradient of the logistic regression objective for both `{−1, 1}` and `{0, 1}` label encodings.
- Analyze how misclassified examples influence the gradient for comparable feature magnitudes.
- Derive the logistic sigmoid from the affine log-odds representation.

These mathematical derivations are presented in the accompanying report.

## 3. Sleep-stage classification

The data consists of 16-dimensional intermediate features from the U-Time neural network, based on a single EEG channel from Sleep-EDF-15. The features are provided in the course dataset; the U-Time network itself is not trained in this assignment.

| Dataset | Samples | Features |
| --- | ---: | ---: |
| Training | 33,724 | 16 |
| Test | 13,901 | 16 |

### Data understanding and preprocessing

Class frequencies are computed using NumPy to characterize the imbalanced five-class training dataset.

| Class | Relative frequency |
| --- | ---: |
| 0 | 52.09% |
| 1 | 9.55% |
| 2 | 25.27% |
| 3 | 4.69% |
| 4 | 8.39% |

### Models and experimental methodology

- **Multinomial logistic regression:** feature standardization, L2 regularization (`C = 1`) and the L-BFGS optimizer.
- **Random forests:** 50, 100 and 200 trees, out-of-bag evaluation, fixed random seed and parallel training.
- **K-nearest neighbors:** feature standardization and grid search over 60 candidate values of `k` using five-fold stratified cross-validation (300 cross-validation fits, followed by refitting the selected model).

Scikit-learn pipelines combine standardization and classification so that preprocessing parameters are estimated only from the appropriate training data, including within each cross-validation fold. Model selection uses training data only; the held-out test set is used for final evaluation. Logistic regression and random forest configurations are evaluated without additional hyperparameter tuning.

### Experimental results

The following 0–1 losses are the original recorded results from the report and saved notebook outputs.

| Model | Training loss | Test loss | OOB error |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.1497 | 0.0996 | — |
| Random forest (50 trees) | 0.0004 | 0.1132 | 0.1519 |
| Random forest (100 trees) | 0.0000 | 0.1101 | 0.1495 |
| Random forest (200 trees) | 0.0000 | 0.1099 | 0.1481 |
| K-nearest neighbors (`k = 46`) | 0.1449 | **0.0991** | — |

**Key findings:** Cross-validation selected `k = 46`. KNN achieved the lowest observed test loss (9.91%, approximately 90.09% accuracy), closely followed by logistic regression. Random forests achieved almost zero training loss but higher test loss, illustrating the gap between training fit and generalization. Increasing the number of trees produced modest improvements in test and out-of-bag errors.

## Implementation

| Material | Link |
| --- | --- |
| Sleep-stage classification notebook | [exercise_3.ipynb](exercise_3/exercise_3.ipynb) |
| Dataset documentation and references | [data/README.md](exercise_3/data/README.md) |
| Assignment statement | [assignment.pdf](assignment.pdf) |
| Submitted report | [report.pdf](report.pdf) |

Dataset source: [Machine Learning course — Sleep data](https://github.com/christian-igel/ML/tree/main/data/Sleep/). The original dataset files and their documentation are retained in the private coursework archive. Confirm redistribution permissions before making them public.

## Reproducing the experiments

Install the dependencies from the repository root, including the additional scikit-learn dependency for this assignment:

```bash
pip install -r requirements.txt
pip install 'scikit-learn<1.10'
cd assignment-03/exercise_3
jupyter lab
```

Open `exercise_3.ipynb` and execute the cells in order. The four CSV files are loaded from the local `data/` directory. Random forest and cross-validation computations use `n_jobs=-1` to enable parallel processing, so execution time depends on available hardware.

The original notebook uses the `penalty="l2"` argument, which its saved output reports as deprecated in scikit-learn 1.8 and scheduled for removal in 1.10. The notebook is retained unchanged; the upper version bound above avoids that planned removal. Results may vary across library versions.

## Technologies

Python · NumPy · scikit-learn · Jupyter
