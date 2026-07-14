from scipy.io import arff
import pandas as pd


data, meta = arff.loadarff("Phishing_Legitimate_full.arff")

df = pd.DataFrame(data)

# Decode byte strings (common in ARFF files)
for col in df.select_dtypes([object]):
    df[col] = df[col].str.decode("utf-8")


from xgboost import XGBClassifier
import numpy as np 
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, f1_score

X = df.drop(columns = 'CLASS_LABEL')
y = df['CLASS_LABEL']
y = df['CLASS_LABEL']
y = y.astype(int)
print(y.dtype)
print(y.unique())
print(type(y.iloc[0]))
X_train,X_test,y_train,y_test = train_test_split(X,y, test_size = 0.2, random_state = 42)
model = XGBClassifier(
 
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