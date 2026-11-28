
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

def fit_predict(X_train, y_train, X_new):
    # Convert subpopulation information to numerical values
    samples = pd.read_csv('samples.csv')
    subpopulations = pd.get_dummies(samples['subpopulation'])
    X_train_with_subpop = np.hstack((X_train, subpopulations.values[:X_train.shape[0]]))

    # Fit the model
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_with_subpop, y_train)

    # Prepare the new data with subpopulation information
    subpopulations_new = pd.get_dummies(samples['subpopulation'])
    X_new_with_subpop = np.hstack((X_new, subpopulations_new.values))

    return model.predict(X_new_with_subpop)
