import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    \"\"\"Train a Ridge Regression model on the training data and make predictions on new data.\n
    \"\"\"\n
    \"\"\"    Parameters:\n
    X_train (numpy array): Training genotype matrix\n
    y_train (numpy array): Training phenotype vector\n
    X_new (numpy array): New genotype matrix for which to make predictions\n
    \"\"\"\n
    \"\"\"    Returns:\n
    numpy array: Predicted phenotypes for the new genotype matrix\n
    \"\"\"\n
    # Create a pipeline with standardization and RidgeCV\n
    model = make_pipeline(\n
        StandardScaler(),\n
        RidgeCV(alphas=np.logspace(-6, 6, 13), cv=5, scoring='neg_mean_squared_error')\n
    )\n
    \n
    # Train the model on the training data\n
    model.fit(X_train, y_train)\n
    \n
    # Make predictions on the new data\n
    y_pred = model.predict(X_new)\n
    \n
    return y_pred
