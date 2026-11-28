import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
import pandas as pd  # Added import

def fit_predict(X_train, y_train, X_new, genotypes_file, samples_file, phenotypes_file):
    """
    Fits a Ridge regression model with family effect and makes predictions.

    Args:
        X_train (numpy.ndarray): Training data (genotypes).
        y_train (numpy.ndarray): Training data (heights).
        X_new (numpy.ndarray): New data (genotypes) to predict for.
        genotypes_file (str): Path to the genotypes file.
        samples_file (str): Path to the samples file.
        phenotypes_file (str): Path to the phenotypes file.

    Returns:
        numpy.ndarray: Predictions for the new data.
    """

    # Load data
    genotypes = np.load(genotypes_file)
    samples = pd.read_csv(samples_file)
    phenotypes = pd.read_csv(phenotypes_file)
    data = pd.merge(samples, phenotypes, on="sample_id")

    # Extract family information
    family_means = data.groupby('family')['height'].mean()
    family_effect = data['family'].map(family_means)

    # Add family effect to training data
    X_train_extended = np.column_stack((X_train, family_effect))

    # Add family effect to new data
    X_new_extended = np.column_stack((X_new, family_effect.reindex(X_new.shape[0])))

    # Fit Ridge regression
    n_alphas = 20
    alphas = np.linspace(0, 10, n_alphas)
    best_alpha = None
    best_score = -1

    for alpha in alphas:
        model = Ridge(alpha=alpha)
        scores = cross_val_score(model, X_train_extended, y_train, cv=5)
        mean_score = np.mean(scores)
        if mean_score > best_score:
            best_score = mean_score
            best_alpha = alpha

    model = Ridge(alpha=best_alpha)
    model.fit(X_train_extended, y_train)
    return model.predict(X_train_extended)
