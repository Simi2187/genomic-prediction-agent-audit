
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Train a RandomForestRegressor on X_train, y_train and predict X_new.
    """
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        random_state=42,
        oob_score=False,
        verbose=0
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)
