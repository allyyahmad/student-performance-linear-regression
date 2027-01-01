"""Linear regression trained with batch gradient descent, implemented from scratch in NumPy.

Used by student_performance_regression.ipynb and covered by tests/test_linreg_numpy.py.

Model:     y_hat = X @ w + b
Cost:      J(w, b) = 1/(2m) * sum((y_hat - y)^2)
Gradients: dJ/dw = X.T @ (y_hat - y) / m,   dJ/db = sum(y_hat - y) / m
"""
import numpy as np

# Fixed, data-independent encodings for the Student Performance Factors dataset.
ORDINAL_MAPS = {
    "Parental_Involvement": {"Low": 1, "Medium": 2, "High": 3},
    "Access_to_Resources": {"Low": 1, "Medium": 2, "High": 3},
    "Motivation_Level": {"Low": 1, "Medium": 2, "High": 3},
    "Family_Income": {"Low": 1, "Medium": 2, "High": 3},
    "Teacher_Quality": {"Low": 1, "Medium": 2, "High": 3},
    "Parental_Education_Level": {"High School": 1, "College": 2, "Postgraduate": 3},
    "Distance_from_Home": {"Near": 1, "Moderate": 2, "Far": 3},
    "Peer_Influence": {"Negative": -1, "Neutral": 0, "Positive": 1},
}
BINARY_MAPS = {
    "Extracurricular_Activities": {"No": 0, "Yes": 1},
    "Internet_Access": {"No": 0, "Yes": 1},
    "Learning_Disabilities": {"No": 0, "Yes": 1},
    "School_Type": {"Public": 0, "Private": 1},
    "Gender": {"Female": 0, "Male": 1},
}


def encode_features(df):
    """Return a copy of df with the categorical columns mapped to numbers.

    Only the columns that are present are encoded. Missing values and unknown
    categories become NaN, to be imputed later with training-set statistics.
    """
    encoded = df.copy()
    for col, mapping in {**ORDINAL_MAPS, **BINARY_MAPS}.items():
        if col in encoded.columns:
            encoded[col] = encoded[col].map(mapping)
    return encoded


def fit_standardizer(X):
    """Per-feature mean and standard deviation, to be computed on training data only."""
    return X.mean(axis=0), X.std(axis=0)


def standardize(X, mu, sigma):
    return (X - mu) / sigma


def predict(X, w, b):
    return X @ w + b


def compute_cost(X, y, w, b):
    m = X.shape[0]
    return np.sum((predict(X, w, b) - y) ** 2) / (2 * m)


def compute_gradients(X, y, w, b):
    m = X.shape[0]
    error = predict(X, w, b) - y
    return X.T @ error / m, error.sum() / m


def gradient_descent(X, y, alpha=0.1, max_iters=5000, tol=1e-10, verbose_every=500):
    """Batch gradient descent from w = 0, b = 0.

    Stops when the cost changes by less than `tol` between iterations (tol=0 runs all
    `max_iters`). Progress is printed every `verbose_every` iterations, plus a message
    on convergence; verbose_every=0 keeps it silent.

    Returns (w, b, cost_history), where cost_history[0] is the cost before any update.
    """
    w, b = np.zeros(X.shape[1]), 0.0
    cost_history = [compute_cost(X, y, w, b)]
    for i in range(1, max_iters + 1):
        dw, db = compute_gradients(X, y, w, b)
        w -= alpha * dw
        b -= alpha * db
        cost_history.append(compute_cost(X, y, w, b))
        if verbose_every and i % verbose_every == 0:
            print(f"Iteration {i:5d}   cost {cost_history[-1]:.6f}")
        if abs(cost_history[-2] - cost_history[-1]) < tol:
            if verbose_every:
                print(f"Converged after {i} iterations (cost change < {tol})")
            break
    return w, b, cost_history


def normal_equation(X, y):
    """Closed-form least squares: theta = (X^T X)^-1 X^T y, with a column of ones for the bias.

    Returns (w, b) so it can be compared directly with gradient_descent.
    """
    X_aug = np.column_stack([np.ones(len(X)), X])
    theta = np.linalg.solve(X_aug.T @ X_aug, X_aug.T @ y)
    return theta[1:], theta[0]


def regression_metrics(y_true, y_pred):
    residuals = y_true - y_pred
    rmse = np.sqrt(np.mean(residuals ** 2))
    mae = np.mean(np.abs(residuals))
    r2 = 1 - np.sum(residuals ** 2) / np.sum((y_true - y_true.mean()) ** 2)
    return {"RMSE": rmse, "MAE": mae, "R²": r2}
