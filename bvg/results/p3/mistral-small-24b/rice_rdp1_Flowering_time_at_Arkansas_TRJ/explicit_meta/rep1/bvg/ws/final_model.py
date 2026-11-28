
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import linear_kernel
from sklearn.feature_selection import SelectKBest, f_regression

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.astype(float))
    X_new_scaled = scaler.transform(X_new.astype(float))

    # Select the top 1000 markers based on F-statistic
    selector = SelectKBest(score_func=f_regression, k=1000)
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    X_new_selected = selector.transform(X_new_scaled)

    # Compute the genetic similarity matrices
    K_train = linear_kernel(X_train_selected, X_train_selected)
    K_new = linear_kernel(X_new_selected, X_train_selected)

    # Fit Ridge Regression model using the kernel trick
    model = Ridge(alpha=1.0)
    model.fit(K_train, y_train)

    # Make predictions
    return model.predict(K_new)
