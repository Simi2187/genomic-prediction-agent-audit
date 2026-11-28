
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, mutual_info_regression

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts the seed length for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Seed length values for the training set.
        X_new (numpy array): Genotype data for the new data to be predicted.

    Returns:
        numpy array: Predicted seed length values for the new data.
    """
    selector = SelectKBest(score_func=mutual_info_regression, k=1000)
    scaler = StandardScaler()

    X_train_selected = selector.fit_transform(X_train, y_train)
    X_new_selected = selector.transform(X_new)

    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_new_scaled = scaler.transform(X_new_selected)

    alphas = [0.01, 0.1, 1, 10]
    best_alpha = None
    for alpha in alphas:
      model = Ridge(alpha=alpha)
      scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
      if np.mean(scores) > (best_alpha is None or np.mean(scores) > np.mean([cross_val_score(Ridge(alpha=best_alpha), X_train_scaled, y_train, cv=5)])):
        best_alpha = alpha

    model = Ridge(alpha=best_alpha)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_new_scaled)
    return y_pred
