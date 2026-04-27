import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import pickle
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
import math
import numpy as np


# Ler o Dataset e declarar as colunas por tipo
path = "./Data/ObesityDataSet_raw_and_data_sinthetic.csv"
df = pd.read_csv(path)
columns_bin = ["family_history_with_overweight","FAVC","SMOKE","SCC"]
columns_cat = ["Gender", "CAEC", "CALC", "MTRANS"]
columns_num = ["Age", "Height", "Weight", "CH2O", "FAF", "NCP", "FCVC", "TUE"]


# Convertendo variáveis binárias (yes/no) para numérico (1/0)
dados_binary = df.filter(columns_bin)
dados_binary_real = dados_binary.apply(lambda col: col.map({'yes': 1, 'no': 0}))

# Convertendo variáveis categóricas com One-Hot Encoding (get_dummies)
dados_cat = df.filter(columns_cat)
dados_cat_norm = pd.get_dummies(dados_cat, dtype=int)

# Normalizando as variáveis numéricas com MinMaxScaler
dados_num = df.filter(columns_num)
scaler = MinMaxScaler()
normalizador = scaler.fit(dados_num)

# Salvamos o normalizador para usar na inferência com os mesmos parâmetros
pickle.dump(normalizador, open('normalizador_obesity.pkl', 'wb'))

dados_num_norm = normalizador.fit_transform(dados_num)
dados_num_norm = pd.DataFrame(dados_num_norm, columns=columns_num)


# print(dados_binary_real)
# print(dados_cat_norm)
# print(dados_num_norm)

# Juntando tudo em um único DataFrame normalizado para o treinamento
dados_norm = pd.concat([dados_num_norm, dados_cat_norm, dados_binary_real], axis=1)
# print(dados_norm.info())

# Hiperparametrização — encontrando o número ótimo de cluster
distorcoes = []
k = range(1, 501)

for i in k:
    cluster_obesity = KMeans(n_clusters = i, random_state = 42).fit(dados_norm)
    distorcoes.append(
        sum(
            np.min(
                cdist(
                    dados_norm,cluster_obesity.cluster_centers_,
                    'euclidean'), axis=1)/dados_norm.shape[0]

            )
        )
    
x0 = k[0]
y0=distorcoes[0]
xn=k[-1]
yn=distorcoes[-1]
distancias =[]
for i in range(len(distorcoes)):
    x = k[i]
    y = distorcoes[i]
    numerador = abs(
        (yn-y0)*x - (xn - x0) *y + xn*y0 - yn*x0
    )
    denominador = math.sqrt(
        (yn-y0)**2 + (xn-x0)**2
    )
    distancias.append(numerador/denominador)
    
numero_clusters_otimo = k[distancias.index(np.max(distancias))]
print("Numero otimo do cluster = ", numero_clusters_otimo)

# Treinamento final com o número ótimo de clusters encontrado
cluster_obesity = KMeans(
    n_clusters=numero_clusters_otimo, random_state=42).fit(dados_norm)

# Salvando o modelo e as colunas usadas no treino
# As colunas precisam ser salvas para garantir a mesma ordem na inferênci
pickle.dump(cluster_obesity, open('cluster_obesity.pkl', 'wb'))
pickle.dump(dados_norm.columns.tolist(), open('colunas_treino.pkl', 'wb'))