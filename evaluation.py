# src/evaluation.py

from sklearn.metrics import f1_score, confusion_matrix

def evaluate(y_true, y_pred):
    f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)

    print("\nF1 Macro:", f1)
    print("\nConfusion Matrix:\n", cm)
