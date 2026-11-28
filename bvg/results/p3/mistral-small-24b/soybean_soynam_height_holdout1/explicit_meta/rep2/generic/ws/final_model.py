
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.feature_selection import SelectFromModel

def fit_predict(X_train, y_train, X_new):
    # Standardize the data
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_new = (X_new - mean) / std

    # Feature selection using Lasso
    lasso = SelectFromModel(ElasticNet(alpha=0.1, l1_ratio=1.0, random_state=42), threshold="median")
    X_train_selected = lasso.fit_transform(X_train, y_train)
    X_new_selected = lasso.transform(X_new)

    # Fit Elastic Net model
    model = ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=42, max_iter=10000)
    model.fit(X_train_selected, y_train)

    # Predict
    return model.predict(X_new_selected)
