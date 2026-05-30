# Medical Embedding Classification using KNN

Author: Carlos Alexandre de Matos

## Dataset

The dataset used in this project is not included in this repository.

To execute the full pipeline, place the required dataset files in the appropriate directories:

* data/raw/
* data/processed/

The repository contains only the source code, documentation, metrics and reports.



## Overview

This project aims to classify genetic syndromes using 320-dimensional embeddings extracted from images.

The objective is to analyze the embedding space and evaluate the performance of a K-Nearest Neighbors (KNN) classifier using cosine and euclidean distance metrics.


## Structure

│   main.py
│   README.md
│   
├───data
│   ├───processed
│   │       baseSyndrome.csv
│   │       
│   └───raw
│           mini_gm_public_v0.1.p
│           
├───metrics
│       confusion_matrix_cosine.png
│       confusion_matrix_euclidean.png
│       model_metrics.csv
│       ROC_AUC_curve.png
│       syndrome_distribution.png
│       tsne.png
│       
└───src
        data.py
        eda.py
        evaluation.py
        model.py
        utils.py


## Installation

1- Create a virtual environment (recommended):

run in terminal  
1.1- python -m venv teste  

1.2- Activate it:  
Windows: ./teste/Scripts/activate  
or Linux and Mac: source teste/bin/activate  

2- Install dependencies:  
2.1- pip install -r requirements.txt  


## How to Run

Run the main pipeline:

python main.py

This will:

- Load and preprocess the dataset  
- Perform exploratory data analysis  
- Generate t-SNE visualization  
- Train and evaluate KNN models  
- Save results  


## Methodology

- Data flattened from hierarchical structure  
- Exploratory Data Analysis  
- Dimensionality reduction using t-SNE to 2D dimension  
- Classification using KNN  
- Evaluation with:

  - Accuracy  
  - F1-Score  
  - AUC  
  - Top-k Accuracy  
  - 10-fold cross-validation  


## Results Summary

- Best performance achieved with Cosine Distance  

- Accuracy:

  - Cosine: 0.8096  
  - Euclidean: 0.7580  

- Best k:

  - Cosine: 9  
  - Euclidean: 14  

- AUC:

  - Cosine: 0.9559  
  - Euclidean: 0.9464  

- F1:

  - Cosine: 0.8019  
  - Euclidean: 0.7458  


## Insights

- Cosine distance consistently outperformed Euclidean distance, indicating that the angular relationship between embeddings is more relevant than absolute distance.  

- This suggests that the embedding space is better structured by direction rather than magnitude.  

- Some overlap between classes was observed in the t-SNE visualization, which may explain specific misclassifications.  


## Requirements

contourpy==1.3.3  
cycler==0.12.1  
fonttools==4.62.1  
joblib==1.5.3  
kiwisolver==1.5.0  
matplotlib==3.10.9  
numpy==2.4.4  
packaging==26.1  
pandas==3.0.2  
pillow==12.2.0  
pyparsing==3.3.2  
python-dateutil==2.9.0.post0  
scikit-learn==1.8.0  
scipy==1.17.1  
seaborn==0.13.2  
six==1.17.0  
threadpoolctl==3.6.0  
tzdata==2026.1  


## Notes

- The dataset is provided as a `.p` (pickle) file  
- If you encounter loading issues, update numpy:  
- The embeddings were already in a good scale; however, applying StandardScaler resulted in an approximate 2% improvement in accuracy  