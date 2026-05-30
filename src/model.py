import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier


def split_dataset(X,y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42, stratify= y)
    return X_train, X_test, y_train, y_test


def get_best_k_cosine(number_range, number_folds, X_train, y_train):
    scores_cosine = []
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    for k in range(1, number_range + 1):
        knn = KNeighborsClassifier(n_neighbors=k, metric='cosine')
        cv_scores_cosine = cross_val_score(knn, X_train, y_train, cv=cv, scoring='accuracy')
        scores_cosine.append(cv_scores_cosine.mean())
    best_k_cosine = np.argmax(scores_cosine) + 1
    print("Melhor K cosine:", best_k_cosine)
    print(f"Melhor accuracy cosine: {max(scores_cosine):.4f}")
    best_model = KNeighborsClassifier(n_neighbors=best_k_cosine, metric = 'cosine')
    return best_model, best_k_cosine
    

def get_best_k_euclidean(number_range, number_folds, X_train, y_train):
    scores_euclidean = []
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    for k in range(1, number_range + 1):
        knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
        cv_scores_euclidean = cross_val_score(knn, X_train, y_train, cv=cv, scoring='accuracy')
        scores_euclidean.append(cv_scores_euclidean.mean())
    best_k_euclidean = np.argmax(scores_euclidean) + 1
    print("Melhor K euclidean:", best_k_euclidean)
    print(f"Melhor accuracy euclidean: {max(scores_euclidean):.4f}")
    print('--------------------------------------')
    best_model = KNeighborsClassifier(n_neighbors=best_k_euclidean, metric = 'euclidean')
    return best_model, best_k_euclidean
