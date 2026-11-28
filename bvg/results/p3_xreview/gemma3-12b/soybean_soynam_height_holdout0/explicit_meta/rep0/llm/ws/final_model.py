import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts on the new data.
    Performs leave-family-out cross-validation.

    Args:
        X_train (numpy array): Training data genotypes (n_samples x n_markers).
        y_train (numpy array): Training data phenotypes (height values).
        X_new (numpy array): New data genotypes (n_samples x n_markers).

    Returns:
        numpy array: Predicted height values for the new data.
    """

    families = np.unique(samples['family'].values)
    n_families = len(families)
    predictions = []

    for i in range(n_families):
        test_family = families[i]
        test_indices = samples[samples['family'] == test_family].index.values
        train_indices = np.setdiff1d(np.arange(len(samples)), test_indices)

        X_train_fold = X_train[train_indices]
        y_train_fold = y_train[train_indices]
        X_test_fold = X_train[test_indices]
        y_test_fold = y_train[test_indices]
        X_new_fold = X_new[test_indices]

        model = Ridge(alpha=1.0)  # Adjusted alpha for regularization.  Can be tuned.
        model.fit(X_train_fold, y_train_fold)
        predictions_fold = model.predict(X_new_fold)
        predictions.extend(predictions_fold)

    return np.array(predictions)
