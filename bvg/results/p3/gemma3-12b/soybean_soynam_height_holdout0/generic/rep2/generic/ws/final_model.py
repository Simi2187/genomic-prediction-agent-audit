
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Load data (for scaling parameters)
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

# Load data
samples = pd.read_csv("samples.csv")
phenotypes = pd.read_csv("phenotypes.csv")
genotypes = np.load("genotypes.npy")

# Merge dataframes
data = pd.merge(samples, phenotypes, on="sample_id")

# Separate features and target
X = genotypes
y = data["height"].values

# Standardize height
y = (y - np.mean(y)) / np.std(y)

# Split data
train_size = int(0.8 * len(y))
X_train = X[:train_size]
y_train = y[:train_size]
X_test = X[train_size:]
y_test = y[train_size:]

# Scale genotypes
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Ridge Regression model with different alpha values
alphas = [0.1, 1.0, 10.0]
best_correlation = -1.0
best_model = None

for alpha in alphas:
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    correlation = np.corrcoef(y_test, y_pred)[0, 1]

    if correlation > best_correlation:
        best_correlation = correlation
        best_model = model

def fit_predict(X_train, y_train, X_new):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)
    model = Ridge(alpha=10.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
