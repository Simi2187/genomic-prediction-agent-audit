
import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

def fit_predict(X_train, y_train, X_new):
    try:
        # Remove zero-variance columns more carefully
        valid_columns = np.where(np.std(X_train, axis=0) > 1e-6)[0]
        X_train = X_train[:, valid_columns]
        X_new = X_new[:, valid_columns]

        # Preprocess training data
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_new_scaled = scaler.transform(X_new)

        # Perform PCA on training data
        pca = PCA(n_components=0.95)
        X_train_pca = pca.fit_transform(X_train_scaled)
        X_new_pca = pca.transform(X_new_scaled)

        # Initialize and fit the Kernel Ridge Regression model with tuned parameters
        model = KernelRidge(kernel='rbf', alpha=0.1, gamma=1)
        model.fit(X_train_pca, y_train)

        # Predict on the new data
        predictions = model.predict(X_new_pca)
        return predictions
    except Exception as e:
        print(f"Error in fit_predict: {str(e)}")
        return np.full(X_new.shape[0], np.nan)
