
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    \
""\
Train a Ridge Regression model on X_train, y_train and predict for X_new.\
\
    Parameters:\
    X_train (numpy array): Training genotypes, shape (n_samples, n_features)\
    y_train (numpy array): Training phenotypes, shape (n_samples,)\
    X_new (numpy array): New genotypes to predict, shape (n_samples, n_features)\
\
    Returns:\
    numpy array: Predicted phenotypes for X_new, shape (n_samples,)\
    \""\
    # Initialize and fit the Ridge Regression model\
    model = Ridge(alpha=1.0)\
    model.fit(X_train, y_train)\
\
    # Make predictions\
    y_pred = model.predict(X_new)\
\
    return y_pred
