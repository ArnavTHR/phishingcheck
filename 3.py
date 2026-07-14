from xgboost import XGBClassifier
import numpy as np 
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score

data = pd.read_csv("maruftamaldataset.csv")
X = data.drop(columns = 'Type')
y = data['Type']
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size = 0.2, random_state = 42)
model = XGBClassifier(
    random_state=42,
    n_estimators=100,
    learning_rate=0.3,
    max_depth=30
)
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