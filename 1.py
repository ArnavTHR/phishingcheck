import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

data = pd.read_csv("legitphish.csv")
X = data.drop(columns = ['ClassLabel', 'URL'])
y = data['ClassLabel']
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size = 0.2, random_state = 42)
model = XGBClassifier()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print("accuracy = ", accuracy_score(y_pred, y_test))
print("f1 score = ", f1_score(y_test, y_pred))

scores = cross_val_score(
    model,
    X,
    y,
    cv=5,
    scoring="accuracy"
)

print("\nCross Validation Scores:", scores)
print("Mean Accuracy:", scores.mean())
print("Std:", scores.std())

import matplotlib.pyplot as plt

# Get feature importance
importance = model.feature_importances_

# Create DataFrame
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

# Sort descending
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print(feature_importance)

# Plot
plt.figure(figsize=(10,6))
plt.barh(feature_importance["Feature"], feature_importance["Importance"])
plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("XGBoost Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()