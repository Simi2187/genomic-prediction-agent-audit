
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new, subpopulations_train, subpopulations_new):
    # Standardize the genotypes using only the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Create a new design matrix with subpopulation correction
    unique_subpops_train = np.unique(subpopulations_train)
    X_train_corrected = np.column_stack((X_train_scaled, np.zeros(len(X_train_scaled))))
    for i, subpop in enumerate(unique_subpops_train):
        X_train_corrected[subpopulations_train == subpop, -1] = i + 1

    # Train a Ridge Regression model with cross-validation for alpha
    model = RidgeCV(alphas=np.logspace(-3, 3, 7), cv=5)
    model.fit(X_train_corrected, y_train)

    # Create a new design matrix for prediction with subpopulation correction
    # Assign new subpopulations a unique code not seen in training
    max_subpop_code = len(unique_subpops_train)
    unique_subpops_new = np.unique(subpopulations_new)
    subpop_codes_new = np.zeros(len(subpopulations_new))
    for i, subpop in enumerate(unique_subpops_new):
        if subpop in unique_subpops_train:
            subpop_codes_new[subpopulations_new == subpop] = np.where(unique_subpops_train == subpop)[0] + 1
        else:
            subpop_codes_new[subpopulations_new == subpop] = max_subpop_code + i + 1

    X_new_corrected = np.column_stack((X_new_scaled, subpop_codes_new))

    return model.predict(X_new_corrected)
