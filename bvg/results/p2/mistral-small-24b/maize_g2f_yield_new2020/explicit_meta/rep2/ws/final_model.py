
import numpy as np
from sklearn.linear_model import ElasticNet

class SafeStandardScaler:
    def fit(self, X, y=None):
        self.mean_ = np.mean(X, axis=0)
        self.scale_ = np.std(X, axis=0)
        return self

    def transform(self, X):
        return (X - self.mean_) / (self.scale_ + 1e-10)  # Add epsilon to avoid division by zero

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        return self.transform(X)

def fit_predict(X_train, y_train, X_new):
    # Standardize the training and new data
    scaler = SafeStandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train the ElasticNet model
    model = ElasticNet(random_state=42)
    model.fit(X_train_scaled, y_train)

    # Predict the new data
    predictions = model.predict(X_new_scaled)
    return predictions
