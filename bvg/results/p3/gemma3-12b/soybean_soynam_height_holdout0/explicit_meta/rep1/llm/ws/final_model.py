import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
import pandas as pd  # Added import

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model and makes predictions on new data.

    Args:
        X_train (numpy.ndarray): Training data (genotypes).
        y_train (numpy.ndarray): Training data (heights).
        X_new (numpy.ndarray): New data (genotypes) to predict for.

    Returns:
        numpy.ndarray: Predictions for the new data.
    """

    # Load data
    genotypes = np.load("genotypes.npy")
    samples = pd.read_csv("samples.csv")
    phenotypes = pd.read_csv("phenotypes.csv")
    data = pd.merge(samples, phenotypes, on="sample_id")

    # Extract family information
    families = data['family'].unique()

    # Perform Leave-One-Family-Out Cross-Validation
    scores = []
    for family in families:
        train_families = [f for f in families if f != family]
        train_data = data[data['family'].isin(train_families)]
        test_data = data[data['family'] == family]

        X_train = genotypes[train_data.index]
        y_train = train_data['height'].values
        X_test = genotypes[test_data.index]
        y_test = test_data['height'].values

        # Fit Ridge regression
        n_alphas = 20
        alphas = np.linspace(0, 10, n_alphas)
        best_alpha = None
        best_score = -1

        for alpha in alphas:
            model = Ridge(alpha=alpha)
            scores_cv = cross_val_score(model, X_train, y_train, cv=5)
            mean_score = np.mean(scores_cv)
            if mean_score > best_score:
                best_score = mean_score
                best_alpha = alpha

        model = Ridge(alpha=best_alpha)
        model.fit(X_train, y_train)
        scores.append(np.mean((model.predict(X_test) - y_test)**2))

    # Calculate Mean Squared Error (MSE) from LOFO
    mse = np.mean(scores)

    # Convert MSE to correlation coefficient (R^2)
    variance = np.var(y_train)
    expected_accuracy = 1 - (mse / variance)

    return model.predict(X_new)
