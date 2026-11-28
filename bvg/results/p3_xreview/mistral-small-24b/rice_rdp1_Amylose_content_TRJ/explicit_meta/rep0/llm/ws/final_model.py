
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    # Robust standardization with explicit handling of zero variance features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_train_scaled = np.nan_to_num(X_train_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    X_new_scaled = scaler.transform(X_new)
    X_new_scaled = np.nan_to_num(X_new_scaled, nan=0.0, posinf=0.0, neginf=0.0)

    # Perform PCA to reduce dimensionality
    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_new_pca = pca.transform(X_new_scaled)

    # Train the model with Ridge Regression (GBLUP)
    model = Ridge(alpha=1.0)
    model.fit(X_train_pca, y_train)

    # Make predictions
    predictions = model.predict(X_new_pca)
    return predictions
