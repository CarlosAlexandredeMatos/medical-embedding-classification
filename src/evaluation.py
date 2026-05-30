import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize


def get_auc_f1_acc(model, X_train, y_train):
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    auc = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc_ovr').mean()
    f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1_weighted').mean()
    acc = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy').mean()
    print(f'AUC : {auc:.4f}')
    print(f'F1: {f1:.4f}')
    print(f'ACC: {acc:.4f}')
    return auc, f1, acc


def metrics_to_csv(acc_cosine, f1_cosine, auc_cosine, best_k_cosine, acc_euclidean, f1_euclidean, auc_euclidean, best_k_euclidean):
    metrics_table = pd.DataFrame({
    'Metrica': ['Accuracy', 'F1-Score', 'AUC', 'Best K'],
    'Cosine': [acc_cosine, f1_cosine, auc_cosine, best_k_cosine],
    'Euclidean': [acc_euclidean, f1_euclidean, auc_euclidean, best_k_euclidean]})
    metrics_table = metrics_table.round(4)
    metrics_table.to_csv('metrics/model_metrics.csv', index = False)


def get_cm(model, X_train, y_train, X_test, y_test, name_model):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True)
    plt.title(f'Confusion Matrix {name_model}')
    plt.xlabel('Predict')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(f'metrics/confusion_matrix_{name_model}.png', dpi=300, bbox_inches='tight')
    plt.show()


def get_roc(model, X, y, name):
    classes = np.unique(y)
    y_bin = label_binarize(y, classes=classes)
    y_score = cross_val_predict(model, X, y, cv = StratifiedKFold(n_splits = 10, shuffle = True, random_state = 42), method='predict_proba')
    fpr, tpr, _ = roc_curve(y_bin.ravel(), y_score.ravel())
    roc_auc = auc(fpr, tpr)

    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

    return roc_auc


def plot_roc_auc(model_1, name_1, name_2, model_2, X_train, y_train):
    plt.figure(figsize=(7,6))
    plt.plot([0, 1], [0, 1], 'k--')
    roc_auc_cosine = get_roc(model_1, X_train, y_train, name_1)
    roc_auc_euclidean = get_roc(model_2, X_train, y_train, name_2)
    plt.xlabel('False Positive')
    plt.ylabel('True Positive')
    plt.title('ROC Curve - Cosine vs Euclidean')
    plt.legend()
    plt.tight_layout()
    plt.savefig("metrics/ROC_AUC_curve.png", dpi=300, bbox_inches='tight')
    plt.show()
