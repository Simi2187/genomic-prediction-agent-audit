
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    # Standardize the data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)
    
    # Apply PCA for dimensionality reduction
    pca = PCA(n_components=100)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_new_pca = pca.transform(X_new_scaled)
    
    # Train a Ridge regression model
    model = Ridge(alpha=1.0, fit_intercept=True, random_state=42)
    model.fit(X_train_pca, y_train)
    
    # Predict on new data
    return model.predict(X_new_pca)
