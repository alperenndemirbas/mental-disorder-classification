import numpy as np
import pandas as pd

df = pd.read_csv("/home/alperendmrbs/projects/mental-disorder-classification/data/Dataset-Mental-Disorders.csv")

df["Suicidal thoughts"] = df["Suicidal thoughts"].str.strip()

df = df.drop(columns = ["Patient Number"])

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, MinMaxScaler

for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.strip()
    df[col] = df[col].str.upper()


binary_cols = ["Suicidal thoughts", "Anorxia", "Mood Swing", "Authority Respect",
               "Try-Explanation", "Aggressive Response", "Ignore & Move-On",
               "Nervous Break-down", "Admit Mistakes", "Overthinking"]

for col in binary_cols:
    df[col] = df[col].map({"YES": 1, "NO": 0})


ordinal_cols = ["Sadness", "Euphoric", "Exhausted", "Sleep dissorder"]
ordinal_mapping = {"SELDOM": 0, "SOMETIMES": 1, "USUALLY": 2, "MOST-OFTEN": 3}

for col in ordinal_cols:
    df[col] = df[col].map(ordinal_mapping)


scale_cols = ["Sexual Activity", "Concentration", "Optimisim"]
for col in scale_cols:
    df[col] = df[col].str.split(" ").str[0].astype(int)


le_target = LabelEncoder()
df["Expert Diagnose"] = le_target.fit_transform(df["Expert Diagnose"])

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

x = df.drop(columns=["Expert Diagnose"])
y = df["Expert Diagnose"]


scaler = MinMaxScaler()
x = scaler.fit_transform(x)


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)


logreg = LogisticRegression(max_iter=1000, random_state=42, multi_class='multinomial', solver='lbfgs', class_weight='balanced')


param_grid = {
    'C': [0.01, 0.1, 1, 10, 100],
    'penalty': ['l2']
}


grid_search = GridSearchCV(
    logreg,
    param_grid=param_grid,
    cv=3,
    verbose=1,
    n_jobs=-1,
    scoring='accuracy'
)


grid_search.fit(x_train, y_train)


best_logreg = grid_search.best_estimator_

joblib.dump(best_logreg, 'model/logistic_regression_model.pkl')
np.save('model/x_test.npy', x_test)
np.save('model/y_test.npy', y_test)
