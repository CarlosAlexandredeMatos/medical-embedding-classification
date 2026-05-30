import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import LabelEncoder



def initial_analysis(dataframe):
    print(f'TIPOS DE DADOS\n{dataframe.dtypes}')
    print('------------------------------------------')
    print(f'\n NUMEROS DE LINHAS: {dataframe.shape[0]} NUMERO DE COLUNAS: {dataframe.shape[1]}')
    print('------------------------------------------')
    print(f'\n ESTRUTURA DO DATAFRAME{dataframe.head(1)}')
    print('------------------------------------------')
    print(f'\n VALORES NULOS: {dataframe.isnull().sum()}')
    print('--------------------------------------')
    print(f'\n VALORES DE AMOSTRA PARA CADA CLASSE{dataframe['syndrome_id'].value_counts()}')
    print('--------------------------------------')


def get_class_distribution(dataframe, target, name_target):
    counts = dataframe[target].value_counts()
    plt.bar(counts.index, counts.values)
    plt.xticks(rotation=45)
    plt.xlabel(f'{name_target}')
    plt.ylabel(f'{name_target} count')
    plt.title(f'{name_target} distribution')
    plt.savefig("metrics/syndrome_distribution.png", dpi=300, bbox_inches='tight')
    plt.show()
    plt.show()
    

def get_tsne(X, y):
    le = LabelEncoder()
    tsne = TSNE(n_components=2, perplexity=50, learning_rate=200, max_iter=1500, random_state=42)

    X_tsne = tsne.fit_transform(X)
    y_encoded = le.fit_transform(y)

    plt.figure(figsize=(10,6))
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], c = y_encoded, cmap='tab10', s=50, alpha=0.75)
    plt.title('t-SNE')
    plt.legend(*scatter.legend_elements(), title = "Classes", bbox_to_anchor = (1.05, 1), loc = 'upper left')
    plt.tight_layout()
    plt.savefig('metrics/tsne.png', dpi=300, bbox_inches='tight')
    plt.show()