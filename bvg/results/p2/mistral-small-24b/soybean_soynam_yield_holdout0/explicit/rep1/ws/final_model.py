
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes and apply PCA
    pca = PCA(n_components=0.95)  # Retain 95% of the variance
    scaler = StandardScaler()
    pca_pipeline = make_pipeline(scaler, pca)

    # Fit PCA pipeline on training data
    pca_pipeline.fit(X_train)
    X_train_pca = pca_pipeline.transform(X_train)

    # Fit Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_pca, y_train)

    # Transform new data using the same pipeline
    X_new_pca = pca_pipeline.transform(X_new)

    # Predict on new data
    y_pred = model.predict(X_new_pca)
    return y_pred
