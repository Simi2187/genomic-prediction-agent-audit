
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Handle NaN values by replacing them with the mean of each SNP
    X_train = np.nan_to_num(X_train, nan=np.nanmean(X_train, axis=0))
    X_new = np.nan_to_num(X_new, nan=np.nanmean(X_train, axis=0))

    # Standardize the genotype data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    # Fit ridge regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    # Make predictions on new data
    return model.predict(X_new)
