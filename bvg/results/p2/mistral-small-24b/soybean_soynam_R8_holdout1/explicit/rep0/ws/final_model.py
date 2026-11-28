
import numpy as np
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    # Create pipeline with standardization and SVR with RBF kernel
    model = make_pipeline(StandardScaler(with_mean=False),
                          SVR(kernel='rbf', C=10.0, epsilon=0.1, gamma='scale'))

    # Fit model
    model.fit(X_train, y_train)

    # Predict
    return model.predict(X_new)
