import pickle
import pandas as pd

columns_bin = ["family_history_with_overweight","FAVC","SMOKE","SCC"]
columns_cat = [
    "Gender_Female", "Gender_Male",
    "CAEC_Always", "CAEC_Frequently", "CAEC_Sometimes", "CAEC_no",
    "CALC_Always", "CALC_Frequently", "CALC_Sometimes", "CALC_no",
    "MTRANS_Automobile", "MTRANS_Bike", "MTRANS_Motorbike",
    "MTRANS_Public_Transportation", "MTRANS_Walking"
]
columns_num = ["Age", "Height", "Weight", "CH2O", "FAF", "NCP", "FCVC", "TUE"]

# Carregando o modelo e o normalizador salvos no treino
colunas_treino = pickle.load(open('colunas_treino.pkl', 'rb'))
cluster_obs = pickle.load(open('cluster_obesity.pkl', 'rb'))
normalizador = pickle.load(open('normalizador_obesity.pkl', 'rb'))

centroides = pd.DataFrame(cluster_obs.cluster_centers_, columns=colunas_treino)
columns_bin = centroides[columns_bin]
dados_cat_norm = centroides[columns_cat]
dados_num_norm = centroides[columns_num]

# Desnormalizando as variáveis numéricas para valores reais
dados_num = normalizador.inverse_transform(dados_num_norm)
dados_num = pd.DataFrame(dados_num, columns=dados_num_norm.columns)

# Para as categóricas, pegamos a categoria com maior valor em cada grupo
grupos_cat = {
    "Gender": ["Gender_Female", "Gender_Male"],
    "CAEC":   ["CAEC_Always", "CAEC_Frequently", "CAEC_Sometimes", "CAEC_no"],
    "CALC":   ["CALC_Always", "CALC_Frequently", "CALC_Sometimes", "CALC_no"],
    "MTRANS": ["MTRANS_Automobile", "MTRANS_Bike", "MTRANS_Motorbike",
               "MTRANS_Public_Transportation", "MTRANS_Walking"]
}

dados_cat = pd.DataFrame()
for variavel, colunas in grupos_cat.items():
    dados_cat[variavel] = dados_cat_norm[colunas].idxmax(axis=1).str.replace(f"{variavel}_", "")

# Para as binárias, arredondamos e convertemos de volta para yes/no
dados_bin = columns_bin.round(0).astype(int).apply(lambda col: col.map({1: 'yes', 0: 'no'}))

# Juntando tudo e exibindo o perfil de cada cluster
perfil_clusters = pd.concat([dados_num, dados_cat, dados_bin], axis=1)
perfil_clusters.index.name = "Cluster"
print(perfil_clusters.to_string())