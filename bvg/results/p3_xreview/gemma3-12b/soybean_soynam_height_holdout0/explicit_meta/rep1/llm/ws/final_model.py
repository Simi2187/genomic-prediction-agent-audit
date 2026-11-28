import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

def fit_predict(X_train, y_train, X_new, families_train):
    """
    Fits a Ridge regression model and makes predictions for new data using leave-family-out cross-validation.

    Args:
        X_train (numpy.ndarray): Training data (genotypes).
        y_train (numpy.ndarray): Training data (heights).
        X_new (numpy.ndarray): New data (genotypes) to predict for.
        families_train (numpy.ndarray): Family IDs for training data.

    Returns:
        numpy.ndarray: Predictions for the new data.
    """
    n_alphas = 10
    alphas = np.logspace(0, 5, n_alphas)  # Expanded alpha grid
    best_alpha = None
    best_score = -np.inf  # Initialize correctly

    gkf = GroupKFold(n_splits=5)
    for train_index, val_index in gkf.split(X_train, y_train, groups=families_train):
        X_train_split = X_train[train_index]
        y_train_split = y_train[train_index]
        X_val_split = X_train[val_index]
        y_val_split = y_train[val_index]

        for alpha in alphas:
            model = Ridge(alpha=alpha)
            model.fit(X_train_split, y_train_split)
            y_pred = model.predict(X_val_split)
            score = r2_score(y_val_split, y_pred)
            if score > best_score:
                best_score = score
                best_alpha = alpha

    model = Ridge(alpha=best_alpha)
    model.fit(X_train, y_train)
    return model.predict(X_new)
