
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.preprocessing import StandardScaler
import scipy.linalg

class GBLUP(BaseEstimator, RegressorMixin):
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.g = None
        self.y_mean = None
        self.u = None
        self.X_train_scaled = None

    def fit(self, X, y):
        # Standardize the data and store the scaled training data
        self.X_train_scaled = self.scaler.fit_transform(X)

        # Calculate the genomic relationship matrix
        n = self.X_train_scaled.shape[0]
        self.g = (self.X_train_scaled @ self.X_train_scaled.T) / (n - 1)

        # Center the genomic relationship matrix
        self.g = self.g - np.outer(np.mean(self.g, axis=0), np.ones(n)) - np.outer(np.ones(n), np.mean(self.g, axis=1)) + np.mean(self.g)

        # Add nugget effect to ensure positive definiteness
        self.g = self.g + np.eye(n) * (1e-6)

        # Calculate the mean of y
        self.y_mean = np.mean(y)

        # Calculate the genomic BLUP solution
        self.u = scipy.linalg.solve(self.g + np.eye(n) * self.alpha, y - self.y_mean, assume_a='pos')

        return self

    def predict(self, X):
        # Scale the new data using the same scaler
        X_scaled = self.scaler.transform(X)

        # Calculate the relationship matrix between training and new samples
        g_new = (X_scaled @ self.X_train_scaled.T) / (self.X_train_scaled.shape[0] - 1)

        # Calculate the predictions
        y_pred = self.y_mean + g_new @ self.u

        return y_pred

def fit_predict(X_train, y_train, X_new):
    model = GBLUP(alpha=10.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
