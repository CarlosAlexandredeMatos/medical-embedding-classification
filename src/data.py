import pickle
import pandas as pd
import numpy as np


def load_data(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
        return data
    

def create_dataframe(data):
    rows = []
    for syndrome_id, subject_dict in data.items():
        for subject_id, img_dict in subject_dict.items():
                for img, vetor in img_dict.items():
                    rows.append({'syndrome_id': syndrome_id, 'subject_id': subject_id, 'image_id': img, 'embedding': vetor})

    dataframe = pd.DataFrame(rows)
    return dataframe


def save_dataframe(dataframe, name_target):
     dataframe.to_csv(f'data/processed/base{name_target}.csv', index = False)


def split_features_target(X, y):
     X_data = np.stack(X.values)
     y_data = np.asarray(y)
     return X_data, y_data
