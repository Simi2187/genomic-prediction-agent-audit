
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5)
    model.fit(X_train_scaled, y_train)
    return model.predict(X_new_scaled)
