
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize and PCA transform
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(X_train)
    pca = PCA(n_components=0.95, random_state=42)
    pca_train = pca.fit_transform(scaled_train)
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(pca_train, y_train)
    
    # Transform new data
    scaled_new = scaler.transform(X_new)
    pca_new = pca.transform(scaled_new)
    
    # Predict
    return model.predict(pca_new)
