
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Bootstrap the training data
    X_train_boot, y_train_boot = resample(X_train_scaled, y_train, replace=True, n_samples=len(X_train), random_state=42)

    model = Ridge(alpha=1.0)
    model.fit(X_train_boot, y_train_boot)

    return model.predict(X_new_scaled)
