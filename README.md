# My-Machine-Learning-Exercise

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

A collection of standalone Python machine learning scripts covering data preprocessing, supervised regression and classification, unsupervised clustering, and model evaluation using NumPy, Pandas, scikit-learn, and Matplotlib.

## Key Features & Exercises

### Regression
- `simple_linear_regression_part.py` — Simple linear regression on CO2 emissions (`FuelConsumptionCo2.csv`).
- `multiple_linear_regression.py` — Multi-feature linear regression on `FuelConsumptionCo2.csv`.
- `polynomial_Regression.py` — Polynomial regression on `FuelConsumptionCo2.csv`.

### Classification
- `k_nearest_neighbors.py` — K-Nearest Neighbors (`KNeighborsClassifier`) on customer categories (`teleCust1000t.csv`).
- `class_desicion_trees.py` — Decision Tree classification on drug response data (`drug200.csv`).
- `class_logestic_regression.py` — Logistic Regression for customer churn prediction (`ChurnData.csv`).
- `SVM_cancer.py` — Support Vector Machine classification on cell samples (`cell_samples.csv`).

### Clustering
- `cluster_Kmeans_random.py` — K-Means clustering on synthetic data.
- `cluster_Kmeans_costumer.py` — K-Means customer segmentation (`Cust_Segmentation.csv`).
- `cluster_hierarchical.py` — Agglomerative hierarchical clustering (`cars_clus.csv`).
- `DBSCAN_weather.py` — Density-based spatial clustering (DBSCAN) on weather station data (`weather-stations20140101-20141231.csv`).

## Tech Stack

- **Language:** Python 3.x
- **Libraries:** `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `cartopy` (for geographic plotting in `DBSCAN_weather.py`)

## Prerequisites

- **Python 3.x**
- `pip` (and optionally a virtual environment)

## Installation & Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/AmirrezaHakam/My-Machine-Learning-Exercise.git
cd My-Machine-Learning-Exercise

# 2. Create and activate a virtual environment
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1

# 3. Install core dependencies
pip install numpy pandas scikit-learn matplotlib
# Optional (for DBSCAN_weather.py):
pip install cartopy
```

Run any exercise script from the repository root (so relative CSV dataset paths resolve correctly):

```bash
python k_nearest_neighbors.py
python simple_linear_regression_part.py
python SVM_cancer.py
```

## Project Structure

```text
.
├── simple_linear_regression_part.py   # Simple linear regression
├── multiple_linear_regression.py      # Multiple linear regression
├── polynomial_Regression.py           # Polynomial regression
├── k_nearest_neighbors.py             # KNN classifier
├── class_desicion_trees.py            # Decision Tree classifier
├── class_logestic_regression.py       # Logistic Regression classifier
├── SVM_cancer.py                      # SVM classifier
├── cluster_Kmeans_random.py           # Synthetic K-Means clustering
├── cluster_Kmeans_costumer.py         # Customer segmentation K-Means
├── cluster_hierarchical.py            # Hierarchical clustering
├── DBSCAN_weather.py                  # DBSCAN weather stations clustering
└── *.csv                              # Companion sample datasets
```

## Contributing & Security

- Please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
- To report a security issue, see [SECURITY.md](SECURITY.md).
- Notable updates are tracked in [CHANGELOG.md](CHANGELOG.md).

## License

No license file is currently present in this repository. All rights reserved by the repository owner unless otherwise specified.
