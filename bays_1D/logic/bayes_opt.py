import numpy as np

from sklearn.gaussian_process import GaussianProcessRegressor
from helpers.utils import get_kernel
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def train_and_evaluate_gp(X, Y, kernel):
    gpr = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True)
    gpr.fit(X, Y)
    return gpr

def cross_validate_gp(X, Y, kernel):
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    Y_pred = np.zeros_like(Y)
    for train_idx, test_idx in kf.split(X):
        gpr_cv = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, normalize_y=True)
        gpr_cv.fit(X[train_idx], Y[train_idx])
        Y_pred[test_idx] = gpr_cv.predict(X[test_idx])
    return Y_pred
