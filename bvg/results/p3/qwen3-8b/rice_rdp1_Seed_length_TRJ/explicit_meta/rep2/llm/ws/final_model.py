import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Center SNP data
    X_train_centered = X_train - np.mean(X_train, axis=0)
    X_new_centered = X_new - np.mean(X_new, axis=0)
    
    # Perform PCA
    pca = PCA(n_components=0.95, random_state=42)
    X_train_pca = pca.fit_transform(X_train_centered)
    X_new_pca = pca.transform(X_new_centered)
    
    # Train a RandomForestRegressor
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_pca, y_train)
    
    # Predict on the test data
    y_pred = model.predict(X_new_pca)
    return y_pred