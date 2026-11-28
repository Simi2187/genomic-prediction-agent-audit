
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler(with_mean=False)
    X_train[:, :14782] = scaler.fit_transform(X_train[:, :14782])
    X_new[:, :14782] = scaler.transform(X_new[:, :14782])

    # Initialize and fit the ridge regression model with optimized alpha
    model = Ridge(alpha=5.0)
    model.fit(X_train, y_train)

    # Make predictions
    return model.predict(X_new)
