
import numpy as np
from sklearn.linear_model import ElasticNet

def fit_predict(X_train, y_train, X_new):
    model = ElasticNet(alpha=0.10, l1_ratio=0.90, max_iter=1000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
