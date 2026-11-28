import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train_std = scaler.fit_transform(X_train)
    X_new_std = scaler.transform(X_new)
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 13))
    ridge.fit(X_train_std, y_train)
    return ridge.predict(X_new_std)
