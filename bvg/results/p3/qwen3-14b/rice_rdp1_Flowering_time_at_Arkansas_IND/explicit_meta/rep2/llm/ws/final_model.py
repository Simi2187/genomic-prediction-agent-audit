import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize the data before training the model
    mean_train = np.mean(X_train, axis=0)
    std_train = np.std(X_train, axis=0)
    std_train[std_train == 0] = 1  # Avoid division by zero
    X_train_std = (X_train - mean_train) / std_train
    X_new_std = (X_new - mean_train) / std_train
    
    # Train model
    model = Ridge(alpha=1.0)
    model.fit(X_train_std, y_train)
    
    # Predict
    return model.predict(X_new_std)
