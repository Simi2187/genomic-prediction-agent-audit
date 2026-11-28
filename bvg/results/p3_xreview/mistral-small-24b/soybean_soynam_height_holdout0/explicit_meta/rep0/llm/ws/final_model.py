
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

def fit_predict(X_train, y_train, X_new):
    # Preprocess the genotype data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Perform SVD to handle ill-conditioned matrix
    svd = TruncatedSVD(n_components=200)  # Further reduced from 300 to 200
    X_train_svd = svd.fit_transform(X_train_scaled)
    X_new_svd = svd.transform(X_new_scaled)

    # Use cross-validation to find the optimal alpha value
    alphas = np.logspace(-1, 1, 20)  # Reduced from 30 to 20
    model = RidgeCV(alphas=alphas, cv=3)  # Reduced cv folds from 5 to 3
    model.fit(X_train_svd, y_train)

    # Make predictions
    y_pred = model.predict(X_new_svd)
    return y_pred
