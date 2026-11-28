
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Apply PCA to reduce dimensionality
    pca = PCA(n_components=0.95)  # Retain 95% of the variance
    X_train_pca = pca.fit_transform(X_train_scaled)

    # Train a Ridge regression model with the best alpha parameter found
    model = Ridge(alpha=1.0)
    model.fit(X_train_pca, y_train)

    # Standardize and transform the new data using the same scaler and PCA
    X_new_scaled = scaler.transform(X_new)
    X_new_pca = pca.transform(X_new_scaled)

    # Make predictions
    predictions = model.predict(X_new_pca)

    return predictions
