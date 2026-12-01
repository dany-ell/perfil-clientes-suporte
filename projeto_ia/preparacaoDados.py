from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ==========================================
# 1. CARREGAMENTO E ANÁLISE INICIAL
# ==========================================
df = pd.read_csv(Path(__file__).with_name('customer_support_tickets.csv'))

print("--- ANÁLISE INICIAL ---")
print(f"Registros brutos: {df.shape[0]} chamados | Atributos: {df.shape[1]}")

# ==========================================
# 2. ENGENHARIA DE RECURSOS E TRATAMENTO
# ==========================================

# A. Calcular o Tempo de Resolução em horas (resolution_time_hours)
df['First Response Time'] = pd.to_datetime(df['First Response Time'])
df['Time to Resolution'] = pd.to_datetime(df['Time to Resolution'])

df['resolution_time_hours'] = (df['Time to Resolution'] - df['First Response Time']).dt.total_seconds() / 3600.0

# B. Calcular a Frequência de Chamados por Cliente (customer_ticket_count)
ticket_counts = df['Customer Email'].value_counts().reset_index()
ticket_counts.columns = ['Customer Email', 'customer_ticket_count']
df = df.merge(ticket_counts, on='Customer Email')

# C. Mapear Prioridade para escala numérica (priority_num)
priority_map = {'Low': 1, 'Medium': 2, 'High': 3, 'Critical': 4}
df['priority_num'] = df['Ticket Priority'].map(priority_map)

# D. Renomear Nota de Satisfação (customer_satisfaction_score)
df['customer_satisfaction_score'] = df['Customer Satisfaction Rating']

# ==========================================
# 3. FILTRAGEM E SELEÇÃO DAS VARIÁVEIS DE ENTRADA
# ==========================================
# Remover chamados pendentes (sem tempo de resolução ou sem nota)
df_cluster = df.dropna(subset=['resolution_time_hours', 'customer_satisfaction_score', 'priority_num']).copy()

# Garantir inconsistências temporais negativas
df_cluster = df_cluster[df_cluster['resolution_time_hours'] >= 0]

# Seleção dos atributos definidos
features = [
    'customer_ticket_count', 
    'resolution_time_hours', 
    'priority_num', 
    'customer_satisfaction_score'
]

X = df_cluster[features]

print(f"Registros válidos para o K-Means: {X.shape[0]}")

# ==========================================
# 4. NORMALIZAÇÃO / PADRONIZAÇÃO (StandardScaler)
# ==========================================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 5. TREINAMENTO DO MODELO K-MEANS
# ==========================================
k = 3  # Definindo 3 perfis/clusters
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
df_cluster['Cluster'] = kmeans.fit_predict(X_scaled)

# ==========================================
# 6. EXIBIÇÃO DOS RESULTADOS (OUTPUTS)
# ==========================================
print("\n--- PERFIL MÉDIO DOS CLUSTERS ENCONTRADOS ---")
cluster_summary = df_cluster.groupby('Cluster')[features].mean().reset_index()
print(cluster_summary)

print("\n--- DISTRIBUIÇÃO DE REGISTROS POR CLUSTER ---")
print(df_cluster['Cluster'].value_counts())

# ==========================================
# SELEÇÃO E MONTAGEM DO DATAFRAME FINAL
# ==========================================

# Seleção das colunas criadas/processadas para o modelo K-Means
colunas_selecionadas = [
    'customer_ticket_count', 
    'resolution_time_hours', 
    'priority_num', 
    'customer_satisfaction_score'
]

# Monta o DataFrame final com as colunas criadas
df_final = df_cluster[colunas_selecionadas].copy()

# Exibe as primeiras linhas do DataFrame pronto
print("--- DATAFRAME MONTADO PARA O K-MEANS ---")
print(df_final.head())
print(f"\nFormato final do DataFrame: {df_final.shape[0]} linhas x {df_final.shape[1]} colunas")

# ==========================================
# 7. VISUALIZAÇÃO DOS CLUSTERS
# ==========================================
fig, axes = plt.subplots(1, 3, figsize=(19, 6))

cluster_counts = df_cluster['Cluster'].value_counts().sort_index()
axes[0].bar(cluster_counts.index.astype(str), cluster_counts.values, color='#4C78A8')
axes[0].set_title('Chamados por perfil')
axes[0].set_xlabel('Cluster')
axes[0].set_ylabel('Quantidade de chamados')

for cluster in sorted(df_cluster['Cluster'].unique()):
    cluster_data = df_cluster[df_cluster['Cluster'] == cluster]
    axes[1].scatter(
        cluster_data['resolution_time_hours'],
        cluster_data['customer_satisfaction_score'],
        label=f'Cluster {cluster}',
        alpha=0.45,
        s=18,
    )
axes[1].set_title('Tempo de resolução x satisfação')
axes[1].set_xlabel('Tempo de resolução (horas)')
axes[1].set_ylabel('Satisfação do cliente')
axes[1].legend()

cluster_profiles = pd.DataFrame(
    kmeans.cluster_centers_,
    columns=[
        'Chamados por cliente',
        'Tempo de resolução',
        'Prioridade',
        'Satisfação',
    ],
    index=[f'Cluster {cluster}' for cluster in range(k)],
)
cluster_profiles.T.plot(kind='bar', ax=axes[2])
axes[2].set_title('Perfil médio (valores padronizados)')
axes[2].set_xlabel('Atributo')
axes[2].set_ylabel('Desvio em relação à média')
axes[2].tick_params(axis='x', rotation=15)
axes[2].legend(title='Perfil')

fig.tight_layout()
output_path = Path(__file__).with_name('graficos_clusters.png')
fig.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\nGráficos salvos em: {output_path}")
plt.show()