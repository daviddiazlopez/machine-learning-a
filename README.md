# Machine Learning A

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikitlearn&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

Implementations and experimental evaluation of machine learning algorithms developed during the **Machine Learning A** course at the University of Copenhagen (MSc in Computer Science, 2026/27).

This repository combines mathematical foundations, from-scratch numerical implementations and applied machine learning experiments using Python, NumPy, scikit-learn and PyTorch. The coursework covers supervised and unsupervised learning, statistical learning theory, data preprocessing, model selection and computer vision.

## Assignments

Each assignment contains its own README, original assignment statement, submitted report, source code and relevant experimental results. The original course assignment numbering is preserved.

| Assignment | Main topics | Materials |
| --- | --- | --- |
| [01 — K-Nearest Neighbors and Regression](assignment-01/) | Vectorized KNN from scratch, validation error, least-squares regression, nonlinear transformations | [Assignment](assignment-01/assignment.pdf) · [Report](assignment-01/report.pdf) · [Code](assignment-01/#implementation) |
| [02 — Preprocessing and Concentration Inequalities](assignment-02/) | Feature scaling, centering, whitening, regularization, Monte Carlo simulation, probability bounds | [Assignment](assignment-02/assignment.pdf) · [Report](assignment-02/report.pdf) · [Code](assignment-02/#implementation) |
| [03 — Optimal Classification, Logistic Regression and Sleep Staging](assignment-03/) | Cross-entropy, scikit-learn pipelines, random forests, stratified cross-validation, hyperparameter selection | [Assignment](assignment-03/assignment.pdf) · [Report](assignment-03/report.pdf) · [Code](assignment-03/#implementation) |
| [05 — Statistical Learning Theory and Convolutional Neural Networks](assignment-05/) | Generalization bounds, Sobel filtering, CNNs, PyTorch datasets, image augmentation | [Assignment](assignment-05/assignment.pdf) · [Report](assignment-05/report.pdf) · [Code](assignment-05/#implementation) |
| [07 — Clustering and Dimensionality Reduction](assignment-07/) | K-means, k-means++, PCA, explained variance, elbow method | [Assignment](assignment-07/assignment.pdf) · [Report](assignment-07/report.pdf) · [Code](assignment-07/#implementation) |

## Selected experiments

| Classification and validation | Computer vision | Dimensionality reduction |
| :---: | :---: | :---: |
| <a href="assignment-01/"><img src="assignment-01/images/knn-validation-variance.png" alt="KNN validation error variance" width="270"></a> | <a href="assignment-05/"><img src="assignment-05/images/G.png" alt="Sobel edge detection" width="270"></a> | <a href="assignment-07/"><img src="assignment-07/images/pca_2d.png" alt="Two-dimensional PCA projection" width="270"></a> |
| Validation-set size and error variance | Gradient magnitude from Sobel filters | PCA retaining 94.33% of variance |

- **Numerical computing:** vectorized KNN evaluating all candidate values of `k` through cumulative voting, and least-squares regression using the Moore–Penrose pseudoinverse.
- **Statistical simulation:** one million Monte Carlo repetitions (20 million Bernoulli draws) comparing empirical tail frequencies with theoretical concentration bounds.
- **Model selection:** sleep-stage classification using logistic regression, random forests and KNN; five-fold stratified grid search over 60 configurations (300 cross-validation fits). The selected KNN achieved 90.09% accuracy on the held-out test set.
- **Deep learning:** implementation of a 43-class traffic-sign CNN and extensions to a PyTorch image augmentation pipeline. The recorded training run is partial; no final test accuracy is reported.
- **Unsupervised learning:** comparison of 40 random and 40 k-means++ initializations, with the best observed partition recovered in 37.5% and 85% of runs, respectively; PCA and elbow-method analysis.

## Technical skills

| Area | Techniques and tools |
| --- | --- |
| Programming and numerical computing | Python, NumPy, vectorization, matrix operations |
| Data preprocessing | Feature scaling, input transformations, class-frequency analysis, image augmentation |
| Machine learning | KNN, linear and logistic regression, random forests, k-means, PCA |
| ML workflows | Scikit-learn pipelines, train/test separation, cross-validation, grid search, out-of-bag evaluation, parallel model fitting |
| Deep learning | PyTorch, torchvision, convolutional layers, ELU, max pooling, DataLoader, Adam, CUDA support |
| Experimental evaluation | Classification error, MSE, R², inertia, explained variance, Monte Carlo simulation, Matplotlib |

## Getting started

Create a virtual environment and install the shared dependencies from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter lab
```

Open each notebook from its corresponding directory and select the Python kernel associated with `.venv`. Keep the original data directory structure, since the notebooks use relative file paths. See the individual assignment READMEs for dataset details and reproduction instructions.

For Assignment 5, install a compatible PyTorch/torchvision build for your platform if the default installation is unsuitable. See the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/) for CUDA-specific options. A GPU is recommended for the full traffic-sign training run, but it is not required for the other assignments.

The GTSRB dataset is not included in the repository. Place the original course dataset in the following location:

```text
assignment-05/exercise_4_2_3/
├── GTSRBTrafficSigns.py
├── Torch_Traffic_Signs_Basic_Template.ipynb
└── GTSRB/
    ├── train/
    └── test/
```

The dataset and generated checkpoint are excluded by the local `.gitignore`. The original dataset loader can also attempt to download the course archive when the data are missing.

## Course context and reproducibility

This is a collection of selected individual coursework from Machine Learning A, Department of Computer Science (DIKU), University of Copenhagen. Original notebooks, reports and saved outputs are preserved. Course-provided templates, assignment statements and datasets are credited to their respective authors; the individual READMEs distinguish supplied materials from the implemented work and document incomplete exercises and reproducibility limitations.

**Publication note:** This collection includes course-provided materials and submitted solutions. Confirm redistribution permissions and remove student identifiers from reports before making the repository public.
