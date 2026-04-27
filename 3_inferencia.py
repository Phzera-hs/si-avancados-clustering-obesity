import pickle
import pandas as pd

columns_bin_original = ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]
columns_cat_original = ["Gender", "CAEC", "CALC", "MTRANS"]
columns_num = ["Age", "Height", "Weight", "CH2O", "FAF", "NCP", "FCVC", "TUE"]

# Carregar arquivos salvos no treino
colunas_treino = pickle.load(open('colunas_treino.pkl', 'rb'))
normalizador   = pickle.load(open('normalizador_obesity.pkl', 'rb'))
cluster_obs    = pickle.load(open('cluster_obesity.pkl', 'rb'))

# DataFrame vazio com todas as colunas do treino (ancora)
paciente_normalizado = pd.DataFrame(columns=colunas_treino)

# Dados do novo paciente
novo_paciente = pd.DataFrame([{
    "Age": 25,
    "Height": 1.75,
    "Weight": 80,
    "CH2O": 2,
    "FAF": 1,
    "NCP": 3,
    "FCVC": 2,
    "TUE": 1,
    "Gender": "Male",
    "CAEC": "Sometimes",
    "CALC": "no",
    "MTRANS": "Public_Transportation",
    "family_history_with_overweight": "yes",
    "FAVC": "yes",
    "SMOKE": "no",
    "SCC": "no"
}])

# Transformar binárias
novo_paciente[columns_bin_original] = novo_paciente[columns_bin_original].apply(
    lambda col: col.map({'yes': 1, 'no': 0})
)

# Normalizar numéricas
novo_paciente[columns_num] = normalizador.transform(novo_paciente[columns_num])

# Expandir categóricas
novo_paciente = pd.get_dummies(novo_paciente, columns=columns_cat_original, dtype=int)

# Alinhar colunas com o treino
novo_paciente_normalizado = pd.concat([novo_paciente, paciente_normalizado]).fillna(0)
novo_paciente_normalizado = novo_paciente_normalizado[colunas_treino]

# Inferir cluster
cluster_paciente = cluster_obs.predict(novo_paciente_normalizado)
print('Cluster do novo paciente: ', cluster_paciente)

# Reconstruir perfil dos clusters
grupos_cat = {
    "Gender": ["Gender_Female", "Gender_Male"],
    "CAEC":   ["CAEC_Always", "CAEC_Frequently", "CAEC_Sometimes", "CAEC_no"],
    "CALC":   ["CALC_Always", "CALC_Frequently", "CALC_Sometimes", "CALC_no"],
    "MTRANS": ["MTRANS_Automobile", "MTRANS_Bike", "MTRANS_Motorbike",
               "MTRANS_Public_Transportation", "MTRANS_Walking"]
}

centroides          = pd.DataFrame(cluster_obs.cluster_centers_, columns=colunas_treino)
dados_cat_norm      = centroides[list(grupos_cat.keys()) if False else [c for g in grupos_cat.values() for c in g]]
dados_num_norm_cent = centroides[columns_num]
dados_bin_norm      = centroides[columns_bin_original]

dados_num_desc = pd.DataFrame(normalizador.inverse_transform(dados_num_norm_cent), columns=columns_num)

dados_cat_desc = pd.DataFrame()
for variavel, colunas in grupos_cat.items():
    dados_cat_desc[variavel] = centroides[colunas].idxmax(axis=1).str.replace(f"{variavel}_", "")

dados_bin_desc = dados_bin_norm.round(0).astype(int).apply(lambda col: col.map({1: 'yes', 0: 'no'}))

perfil_clusters = pd.concat([dados_num_desc, dados_cat_desc, dados_bin_desc], axis=1)
perfil_clusters.index.name = "Cluster"

# Exibir resultado
cluster_id = cluster_paciente[0]
print('\nCluster do novo paciente:', cluster_id)
print('\nPerfil do cluster:')
print(perfil_clusters.loc[cluster_id])