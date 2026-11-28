def fit_predict(X_train, y_train, X_new):
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    import joblib

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = Ridge(alpha=1.0, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_new_scaled)
    return y_pred