
import numpy as np
from sklearn.linear_model import ElasticNet
from scipy.stats import pearsonr  # Corrected import

def fit_predict(X_train, y_train, X_new):
    model = ElasticNet(alpha=1.0, l1_ratio=0.5, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
