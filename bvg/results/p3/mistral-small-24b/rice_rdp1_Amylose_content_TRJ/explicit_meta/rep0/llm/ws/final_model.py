
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    # Standardize the training and new data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Perform PCA on the training data
    pca = PCA(n_components=0.9)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_new_pca = pca.transform(X_new_scaled)

    # Train the model with the best hyperparameters from the nested cross-validation
    model = KernelRidge(alpha=100000.0, kernel='linear', gamma=0.001)
    model.fit(X_train_pca, y_train)

    # Make predictions
    predictions = model.predict(X_new_pca)
    return predictions
