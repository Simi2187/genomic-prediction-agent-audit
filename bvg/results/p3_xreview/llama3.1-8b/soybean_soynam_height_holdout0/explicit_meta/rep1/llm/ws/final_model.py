import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
def fit_predict(X_train, y_train, X_new, groups):
    model = Ridge(alpha=1.0)
    kf = GroupKFold(n_splits=5)
    predictions = []
    for train_idx, _ in kf.split(X_train, y_train, groups=groups):
        X_train_fold = X_train[train_idx]
        y_train_fold = y_train[train_idx]
        model.fit(X_train_fold, y_train_fold)
        predictions.append(model.predict(X_new))
    return np.mean(predictions, axis=0)
