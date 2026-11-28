
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Select markers with non-zero variance
    marker_variance = np.var(X_train, axis=0)
    valid_markers = marker_variance > 0
    X_train_selected = X_train[:, valid_markers]
    X_new_selected = X_new[:, valid_markers]

    # Standardize the selected genotype data without centering
    scaler = StandardScaler(with_mean=False)
    X_train_selected_std = scaler.fit_transform(X_train_selected)
    X_new_selected_std = scaler.transform(X_new_selected)

    # Train a Ridge Regression model with increased alpha
    model = Ridge(alpha=100.0)
    model.fit(X_train_selected_std, y_train)

    # Make predictions on the new data
    y_pred = model.predict(X_new_selected_std)
    return y_pred
