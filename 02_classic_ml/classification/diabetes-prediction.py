import numpy as np
import pandas as pd
from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv('data/diabetes.csv')
print(df.shape)
print(df.head(3))

# جایگزینی صفرهای غیرمنطقی با میانه
cols_with_zero = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in cols_with_zero:
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].median())

print(df.describe())

x = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

model = make_pipeline(
    StandardScaler(),
    linear_model.LogisticRegression(max_iter=1000)
)
model.fit(X_train, y_train)

out = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, out))
print(classification_report(y_test, out))

# پیش‌بینی نمونه جدید
hanix = np.array([[0, 100, 80, 20, 90, 22, 0, 31]])
print("Prediction:", model.predict(hanix))