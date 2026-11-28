import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Train a Ridge regression model on the training data
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    
    # Make predictions on new data
    return model.predict(X_new)
