import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder

def fit_predict(X_train, y_train, X_new):
    # Initialize the Ridge Regression model
    model = Ridge(alpha=1.0)

    # Encode subpopulation as categorical variables
    encoder = OneHotEncoder(handle_unknown='ignore')
    subpopulation_encoded_train = encoder.fit_transform(X_train[:, -1].reshape(-1, 1)).toarray()
    subpopulation_encoded_new = encoder.transform(X_new[:, -1].reshape(-1, 1)).toarray()

    # Prepare the data
    X_train_processed = np.hstack([X_train[:, :-1], subpopulation_encoded_train])
    X_new_processed = np.hstack([X_new[:, :-1], subpopulation_encoded_new])

    # Fit the model
    model.fit(X_train_processed, y_train)

    # Make predictions
    return model.predict(X_new_processed)
