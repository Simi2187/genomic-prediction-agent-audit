
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.stats import pearsonr

def fit_predict(genotypes, samples, phenotypes):
    """
    Performs family-wise cross-validation to estimate the predictive accuracy
    of a ridge regression model for soybean height.

    Args:
        genotypes (np.ndarray): Genotype data (individuals x SNPs).
        samples (pd.DataFrame): Sample information (sample_id, family, n_environments).
        phenotypes (pd.DataFrame): Phenotype data (sample_id, height).

    Returns:
        float: Estimated Pearson correlation (expected_accuracy) between predicted
               and observed heights on the hold-out families.
    """

    # Merge dataframes
    data = pd.merge(samples, phenotypes, on="sample_id")

    # Split into training and testing families using K-fold cross-validation
    families = data['family'].unique()
    kf = KFold(n_splits=5, shuffle=True, random_state=42)  # Use KFold for family-wise CV
    correlations = []

    for train_families, test_families in kf.split(families):
        train_data = data[data['family'].isin(families[train_families])]
        test_data = data[data['family'].isin(families[test_families])]

        # Separate features and target variable
        X_train = genotypes[train_data['sample_id'].values - 1]
        y_train = train_data['height'].values
        X_test = genotypes[test_data['sample_id'].values - 1]
        y_test = test_data['height'].values

        # Train the Ridge Regression model
        model = Ridge(alpha=0.1)  # Tune alpha as needed
        model.fit(X_train, y_train)

        # Predict on the test set and calculate Pearson correlation
        y_pred = model.predict(X_test)
        correlation, _ = pearsonr(y_test, y_pred)
        correlations.append(correlation)

    # Return the average Pearson correlation across folds
    return np.mean(correlations)
