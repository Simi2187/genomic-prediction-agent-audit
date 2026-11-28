
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new, families_train, families_new):
    # Create family-specific intercepts for training and new data
    families = np.unique(np.concatenate((families_train, families_new)))
    family_intercepts = np.zeros(len(families))
    for i, family in enumerate(families):
        family_mask = families_train == family
        if np.any(family_mask):
            family_intercepts[i] = np.mean(y_train[family_mask])

    # Standardize the data
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_new = (X_new - mean) / std

    # Create family-specific intercepts for training and new data
    train_intercepts = family_intercepts[np.searchsorted(families, families_train)]
    new_intercepts = family_intercepts[np.searchsorted(families, families_new)]

    X_train_with_intercepts = np.column_stack((X_train, train_intercepts))
    X_new_with_intercepts = np.column_stack((X_new, new_intercepts))

    # Fit Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_with_intercepts, y_train)

    # Predict
    return model.predict(X_new_with_intercepts)
