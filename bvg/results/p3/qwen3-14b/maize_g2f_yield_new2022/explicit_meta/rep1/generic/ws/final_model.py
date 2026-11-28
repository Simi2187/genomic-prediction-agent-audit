import numpy as np
from sklearn.linear_model import Ridge
from sklearn.feature_selection import SelectKBest, f_regression

def fit_predict(X_train, y_train, X_new):
    # Feature selection
    selector = SelectKBest(score_func=f_regression, k=25)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_new_selected = selector.transform(X_new)

    # Train ridge regression model
    model = Ridge(alpha=0.5)
    model.fit(X_train_selected, y_train)
    return model.predict(X_new_selected)
