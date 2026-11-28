
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    # Create a Ridge regression model with cross-validation
    ridge = RidgeCV(alphas=np.logspace(-3, 3, 100))
    # Fit the model to the training data
    ridge.fit(X_train, y_train)
    # Make predictions on new data
    return ridge.predict(X_new)
