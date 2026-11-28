
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer

def fit_predict(X_train, y_train, X_new):
    # Impute missing values
    imputer = SimpleImputer(missing_values=np.nan, strategy='mean')
    X_train = imputer.fit_transform(X_train)
    X_new = imputer.transform(X_new)

    # Standardize the genotypes
    X_train_mean = X_train.mean(axis=0)
    X_train_std = X_train.std(axis=0)
    X_train_std[X_train_std == 0] = 1  # Avoid division by zero
    X_train = (X_train - X_train_mean) / X_train_std
    X_new = (X_new - X_train_mean) / X_train_std

    # Fit the ridge regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_new)
    return y_pred
