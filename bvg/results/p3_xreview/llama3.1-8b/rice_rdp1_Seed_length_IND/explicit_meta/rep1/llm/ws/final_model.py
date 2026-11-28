import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import r2_score
def fit_predict_corr(X_train, y_train, X_new, subpopulations, k_folds=5):
    kf = StratifiedKFold(n_splits=k_folds, shuffle=True, random_state=42)
    scores = []
    for train_idx, test_idx in kf.split(X_train, subpopulations):
        X_train_fold, X_test_fold = X_train[train_idx], X_train[test_idx]
        y_train_fold, y_test_fold = y_train[train_idx], y_train[test_idx]
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train_fold, y_train_fold)
        y_pred_fold = model.predict(X_test_fold)
        scores.append(np.corrcoef(y_test_fold, y_pred_fold)[0, 1])
    return np.mean(scores)
