
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Apply PCA for dimensionality reduction
    pca = PCA(n_components=0.95)
    X_train_pca = pca.fit_transform(X_train)
    X_new_pca = pca.transform(X_new)
    
    # Train Ridge Regression model
    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_pca, y_train)
    
    return model.predict(X_new_pca)
