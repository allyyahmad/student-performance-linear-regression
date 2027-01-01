# Student Performance Factors — Linear Regression from Scratch

![tests](https://github.com/allyyahmad/student-performance-linear-regression/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

Predicting students' exam scores from 19 factors (study habits, attendance, family background and school environment) using **linear regression trained with gradient descent implemented from scratch in NumPy**. The implementation is verified against the closed-form normal equation and scikit-learn. Residual analysis then uncovers a small group of anomalous records that distort the standard metrics.

## Key results

| | Value |
|---|---|
| Mean absolute error (test) | **0.56 points** |
| R² (test, all records) | 0.60 |
| R² (test, excluding 10 anomalous records ≈ 1%) | **0.986** |
| 5-fold CV R² range | 0.59 – 0.90 (MAE stays at 0.38 – 0.58) |
| Gradient descent vs normal equation | max weight difference 1.4 × 10⁻⁶ |

**For about 99% of students, exam score is almost perfectly linear in the recorded factors.** The remaining 0.8% (50 records) score 15–30 points *above* anything the factors explain, and one score is 101, which is impossible. These records dominate RMSE and R² and make a single-split R² unreliable. MAE and cross-validation give the honest picture.

<p align="center">
  <img src="assets/residuals.png" alt="Predicted vs actual and residual plots" width="95%">
</p>

## What matters most?

The features are standardised, so each bar shows the effect on the score of a one-standard-deviation increase in that factor:

<p align="center">
  <img src="assets/feature_effects.png" alt="Standardised regression coefficients" width="65%">
</p>

- **Attendance and hours studied dominate.** Each extra percentage point of attendance adds about 0.2 points, and each extra study hour about 0.3 points.
- **Previous scores, access to resources, parental involvement and tutoring** come next.
- **Distance from home and learning disabilities** are the only factors that lower scores.
- **Sleep hours, gender and school type** have essentially no effect.

## Implementation

The model lives in [`linreg_numpy.py`](linreg_numpy.py). The notebook imports it and walks through the analysis.

| Piece | Details |
|---|---|
| Model | $\hat{y} = Xw + b$ |
| Cost | Mean squared error, $J = \frac{1}{2m}\sum(\hat{y}-y)^2$ |
| Optimiser | Vectorised batch gradient descent with a convergence tolerance; learning-rate comparison |
| Verification | Normal equation $\theta = (X^\top X)^{-1}X^\top y$ and `sklearn.linear_model.LinearRegression` |
| Preprocessing | Ordinal / binary encoding. Mode imputation and standardisation use **training-set statistics only** |
| Evaluation | RMSE, MAE, R², residual analysis, 5-fold cross-validation |

<p align="center">
  <img src="assets/cost_convergence.png" alt="Cost convergence and learning-rate comparison" width="85%">
</p>

## Tests

[`tests/test_linreg_numpy.py`](tests/test_linreg_numpy.py) has 19 tests. They run with `pytest` in a few seconds, and GitHub Actions runs them on Python 3.10 and 3.12 for every push.

- **Gradients:** the analytic gradients match central-difference numerical gradients (relative error < 10⁻⁶) and are zero at the least-squares solution.
- **Solver:** gradient descent converges to the normal-equation solution, and the normal equation matches `numpy.linalg.lstsq`. Both recover the exact parameters of noiseless data.
- **Training behaviour:** the cost decreases at every step for a stable learning rate, diverges for one that is too large, and runs are reproducible.
- **Preprocessing and metrics:** standardisation uses training statistics only, and the categorical encodings map missing or unknown values to NaN without touching the input. RMSE, MAE and R² match known values.

```bash
pip install numpy pandas pytest
pytest tests -v
```

## Usage

```python
from linreg_numpy import fit_standardizer, gradient_descent, predict, regression_metrics, standardize

mu, sigma = fit_standardizer(X_train)
w, b, cost_history = gradient_descent(standardize(X_train, mu, sigma), y_train, alpha=0.1)
print(regression_metrics(y_test, predict(standardize(X_test, mu, sigma), w, b)))
```

## Project structure

```
├── student_performance_regression.ipynb   # EDA → encoding → GD from scratch → verification → residual analysis
├── linreg_numpy.py                        # Model, cost, gradients, gradient descent, normal equation, encoding, metrics
├── tests/test_linreg_numpy.py             # Numerical gradient checks + solver, preprocessing and metric tests
├── .github/workflows/tests.yml            # CI: runs the test suite on every push
├── assets/                                # Figures used in this README
├── data/                                  # StudentPerformanceFactors.csv goes here (not committed)
├── requirements.txt
└── LICENSE
```

## Getting started

```bash
git clone https://github.com/allyyahmad/student-performance-linear-regression.git
cd student-performance-linear-regression
pip install -r requirements.txt
```

Download `StudentPerformanceFactors.csv` from Kaggle's [Student Performance Factors](https://www.kaggle.com/datasets/lainguyn123/student-performance-factors) dataset into `data/`, then run the notebook.

## License

[MIT](LICENSE)
