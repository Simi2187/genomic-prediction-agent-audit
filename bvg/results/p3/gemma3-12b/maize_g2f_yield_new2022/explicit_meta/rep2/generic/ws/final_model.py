
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Scale the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train the Elastic Net model
    model = ElasticNet(alpha=0.1000, l1_ratio=0.1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Scale the new data
    X_new_scaled = scaler.transform(X_new)

    # Make predictions
    y_pred = model.predict(X_new_scaled)
    return y_pred
