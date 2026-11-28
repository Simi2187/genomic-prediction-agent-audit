
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    # Train RidgeCV model with appropriate alpha range
    model = RidgeCV(alphas=np.logspace(-6, 6, 10), cv=3)
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_new)
    return y_pred
