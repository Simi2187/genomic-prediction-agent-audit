
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

def fit_predict(X_train, y_train, X_new, subpopulations_train, subpopulations_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Bootstrap the training data
    X_train_boot, y_train_boot = resample(X_train_scaled, y_train, replace=True, n_samples=len(X_train), random_state=42)
    subpopulation_train_boot = resample(subpopulations_train, replace=True, n_samples=len(X_train), random_state=42)

    # Create a new design matrix with subpopulation correction
    X_train_boot_corrected = np.column_stack((X_train_boot, np.zeros(len(X_train_boot))))
    unique_subpops = np.unique(subpopulation_train_boot)
    for i, subpop in enumerate(unique_subpops):
        X_train_boot_corrected[subpopulation_train_boot == subpop, -1] = i + 1

    model = Ridge(alpha=1.0)
    model.fit(X_train_boot_corrected, y_train_boot)

    # Create a new design matrix for validation with subpopulation correction
    X_new_corrected = np.column_stack((X_new_scaled, np.zeros(len(X_new))))
    for i, subpop in enumerate(unique_subpops):
        X_new_corrected[subpopulations_new == subpop, -1] = i + 1

    return model.predict(X_new_corrected)
