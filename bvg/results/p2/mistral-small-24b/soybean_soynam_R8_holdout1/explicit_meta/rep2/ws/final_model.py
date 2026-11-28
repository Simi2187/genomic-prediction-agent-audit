import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import BayesianRidge

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Create family-specific intercepts
    encoder = OneHotEncoder(sparse_output=False)
    families = y_train.reshape(-1, 1)  # Assuming y_train contains family information
    family_intercepts = encoder.fit_transform(families)

    # Combine genotypes and family intercepts
    X_train_combined = np.hstack([X_train_scaled, family_intercepts])
    X_new_combined = np.hstack([X_new_scaled, encoder.transform(y_train.reshape(-1, 1))])

    # Use Bayesian Ridge regression for genomic prediction
    model = BayesianRidge()
    model.fit(X_train_combined, y_train)

    # Predict new data
    predictions = model.predict(X_new_combined)
    return predictions
