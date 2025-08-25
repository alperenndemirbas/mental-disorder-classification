import joblib
import numpy as np


model = joblib.load('model/logistic_regression_model.pkl')


x_test = np.load('model/x_test.npy')
y_test = np.load('model/y_test.npy')


y_pred = model.predict(x_test)


from sklearn.metrics import accuracy_score, classification_report
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))