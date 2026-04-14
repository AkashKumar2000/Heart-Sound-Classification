from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def evaluate(model, X_val, y_val):
    preds = (model.predict(X_val) > 0.5).astype(int)

    print("\n Classification Report:")
    print(classification_report(y_val, preds))

    print("\n Confusion Matrix:")
    print(confusion_matrix(y_val, preds))
