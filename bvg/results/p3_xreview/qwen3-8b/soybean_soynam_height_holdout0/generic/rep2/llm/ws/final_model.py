
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize SNPs
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train_std = (X_train - mean) / std
    X_new_std = (X_new - mean) / std
    
    # Train model with tuned alpha
    model = Ridge(alpha=10.0)
    model.fit(X_train_std, y_train)
    
    # Predict
    return model.predict(X_new_std)
