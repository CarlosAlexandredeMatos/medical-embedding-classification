from src.data import load_data, create_dataframe, split_features_target, save_dataframe
from src.eda import initial_analysis, get_class_distribution, get_tsne
from src.utils import target, path, name_target
from src.model import split_dataset, get_best_k_cosine, get_best_k_euclidean
from src.evaluation import get_auc_f1_acc, metrics_to_csv, get_cm, get_roc, plot_roc_auc


# Carregar os dados e converter em dataframe para melhor manipulação com pandas.
data = load_data(path)
base_syndrome = create_dataframe(data)


# analise inicial dos dados e distribuição de classes
initial_analysis(base_syndrome)
get_class_distribution(base_syndrome, target, name_target)


# Salvar dados (não foi necessario tratamento de dados nesta tabela por hora)
save_dataframe(base_syndrome, name_target)


#divisão de features e target e geração do t-SNE
X_syndrome, y_syndrome = split_features_target(base_syndrome['embedding'], base_syndrome['syndrome_id'])
get_tsne(X_syndrome, y_syndrome)


# Divisão entre dataset treino e dataset teste
X_train, X_test, y_train, y_test = split_dataset(X_syndrome, y_syndrome)


# Selecionar melhor K de 1 a 15 utilizando validação cruzada 10 dobras
model_cosine, best_k_cosine = get_best_k_cosine(15, 10, X_train, y_train)
model_euclidean, best_k_euclidean = get_best_k_euclidean(15, 10, X_train, y_train)


# Coletar AUC e F1
print('\n METRICAS COSINE')
auc_cosine, f1_cosine, acc_cosine = get_auc_f1_acc(model_cosine, X_train, y_train)
print('\n METRICAS EUCLIDEAN')
auc_euclidean, f1_euclidean, acc_euclidean = get_auc_f1_acc(model_euclidean, X_train, y_train)


# Criar tabela com as metricas 
table_metrics = metrics_to_csv(acc_cosine, f1_cosine, auc_cosine, best_k_cosine, acc_euclidean, f1_euclidean, auc_euclidean, best_k_euclidean)


# Gerar o confusion matrix no dataset de teste
get_cm(model_cosine, X_train, y_train, X_test, y_test, 'cosine')
get_cm(model_euclidean, X_train, y_train, X_test, y_test, 'euclidean')


# Gerar curva ROC AUC
visualie = plot_roc_auc(model_cosine, 'cosine', 'euclidean', model_euclidean, X_train, y_train)