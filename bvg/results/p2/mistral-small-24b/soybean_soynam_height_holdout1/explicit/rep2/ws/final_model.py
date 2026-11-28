import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on the training data and predict new individuals.

    Parameters:
    X_train (numpy array): Training genotypes (n_samples_train, n_markers)
    y_train (numpy array): Training phenotypes (n_samples_train,)
    X_new (numpy array): New genotypes to predict (n_samples_new, n_markers)

    Returns:
    numpy array: Predictions for new individuals (n_samples_new,)
    """
    y_train = (y_train - np.mean(y_train)) / np.std(y_train)
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
