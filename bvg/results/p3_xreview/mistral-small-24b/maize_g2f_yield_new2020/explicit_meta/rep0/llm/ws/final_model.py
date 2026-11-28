
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Impute missing values
    imputer = SimpleImputer(strategy='mean')
    X_train = imputer.fit_transform(X_train)
    X_new = imputer.transform(X_new)

    # Standardize the genotype data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    model = RidgeCV(alphas=[0.1, 1.0, 10.0], cv=5)
    model.fit(X_train, y_train)
    return model.predict(X_new)
