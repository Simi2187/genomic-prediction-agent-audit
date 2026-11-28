import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

def fit_predict(X_train, y_train, X_new):
    """
    Fits a linear regression model to the training data and predicts
    phenotypes for the new data.

    Args:
        X_train (numpy.ndarray): Training genotypes.
        y_train (numpy.ndarray): Training phenotypes.
        X_new (numpy.ndarray): New genotypes to predict phenotypes for.

    Returns:
        numpy.ndarray: Predicted phenotypes for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred

def cross_validate(X, y, n_folds=5):
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    r2_scores = []
    for train_index, test_index in kf.split(X):
        X_train, X_test = X[train_index], X[test_index]
        y_train, y_test = y[train_index], y[test_index]
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        r2_scores.append(r2)
    return np.mean(r2_scores)
