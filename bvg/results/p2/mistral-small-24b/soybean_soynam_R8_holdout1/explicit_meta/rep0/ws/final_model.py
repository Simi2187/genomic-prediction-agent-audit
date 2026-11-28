
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes, handling zero standard deviations
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0)
    std[std == 0] = 1  # Avoid division by zero
    X_train_scaled = (X_train - mean) / std
    X_new_scaled = (X_new - mean) / std

    # Perform PCA to reduce dimensionality
    pca = PCA(n_components=0.95)  # Retain 95% of the variance
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_new_pca = pca.transform(X_new_scaled)

    # Create a pipeline with Gaussian Process Regressor
    kernel = ConstantKernel(1.0) * RBF(length_scale=1.0)
    pipeline = Pipeline([
        ('gaussian_process', GaussianProcessRegressor(kernel=kernel, random_state=42))
    ])

    # Train the model
    pipeline.fit(X_train_pca, y_train)

    # Make predictions
    return pipeline.predict(X_new_pca)
