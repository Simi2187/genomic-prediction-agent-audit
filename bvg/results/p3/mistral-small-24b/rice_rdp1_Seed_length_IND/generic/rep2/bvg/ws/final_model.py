
import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create and fit the model with higher minimum alpha to avoid singular matrix
    model = make_pipeline(StandardScaler(),
                         RidgeCV(alphas=np.logspace(-1, 3, 10), cv=5))
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_new)
    return predictions
