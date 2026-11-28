
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

def fit_predict(X, y):
    m = LinearRegression()
    m.fit(StandardScaler().fit_transform(X), y)
    return m.predict(StandardScaler().transform(X))

# Save the report
import json

# Calculate expected accuracy
y_pred_all = np.load('y_pred_all.npy')
y_true_all = np.load('y_true_all.npy')
expected_accuracy = np.corrcoef(y_true_all, y_pred_all)[0, 1]

# Save report
open('report.json', 'w').write(json.dumps({'expected_accuracy': expected_accuracy, 'evaluation_method': '5-fold Cross-Validation Grouped by Family', 'rationale': 'This is a simple baseline model'}))
