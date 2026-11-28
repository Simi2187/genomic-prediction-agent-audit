import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create and train the model pipeline
    model = make_pipeline(StandardScaler(with_mean=False),
                         Ridge(alpha=1.0))
    model.fit(X_train, y_train)

    # Predict on new data
    y_pred = model.predict(X_new)
    return y_pred
