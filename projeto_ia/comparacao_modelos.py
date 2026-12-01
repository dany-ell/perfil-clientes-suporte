import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# 1 Preparação de Dados
df = pd.read_csv('customer_support_tickets.csv')

# Calculando tempo de resolução em horas
df['First Response Time'] = pd.to_datetime(df['First Response Time'])
df['Time to Resolution'] = pd.to_datetime(df['Time to Resolution'])
df['resolution_time_hours'] = (df['Time to Resolution'] - df['First Response Time']).dt.total_seconds() / 3600.0

# Contagem de chamados
ticket_counts = df['Customer Email'].value_counts().reset_index()
ticket_counts.columns = ['Customer Email', 'customer_ticket_count']
df = df.merge(ticket_counts, on='Customer Email')
df['customer_satisfaction_score'] = df['Customer Satisfaction Rating']

# Limpando registros ausentes
df_valid = df.dropna(subset=['resolution_time_hours', 'customer_satisfaction_score', 'Ticket Priority']).copy()
df_valid = df_valid[df_valid['resolution_time_hours'] >= 0]

# 2. CRIAÇÃO DA VARIÁVEL-ALVO (TARGET Y)
# Se a prioridade for 'High' ou 'Critical', vira 1 (Alta Prioridade). 
# Se for 'Low' ou 'Medium', vira 0 (Rotina).
df_valid['is_high_priority'] = df_valid['Ticket Priority'].apply(
    lambda x: 1 if x in ['High', 'Critical'] else 0
)

# Definindo Entradas (X) e Saída (y)
features = ['customer_ticket_count', 'resolution_time_hours', 'customer_satisfaction_score']
X = df_valid[features]
y = df_valid['is_high_priority']

# 3. Divisão de Treino e Teste (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Tamanho do Treino: {X_train.shape[0]} amostras")
print(f"Tamanho do Teste: {X_test.shape[0]} amostras\n")


# 4. Normalização 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # APRENDE as médias no treino e transforma
X_test_scaled = scaler.transform(X_test)       # APENAS APLICA o que aprendeu no teste (Evita Data Leakage)


# 5. TREINAMENTO DOS DOIS ALGORITMOS

# Modelo 1: Regressão Logística
log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train_scaled, y_train)

# Modelo 2: Árvore de Decisão, evitar decorar os dados - overfitting)
tree_clf = DecisionTreeClassifier(random_state=42, max_depth=3)
tree_clf.fit(X_train_scaled, y_train)

# 6. PREVISÕES E COMPARAÇÃO DE MÉTRICAS NO TESTE

y_pred_log = log_reg.predict(X_test_scaled)
y_pred_tree = tree_clf.predict(X_test_scaled)

print("--- DESEMPENHO: REGRESSÃO LOGÍSTICA ---")
print(f"Acurácia: {accuracy_score(y_test, y_pred_log):.4f}")
print(f"Precisão: {precision_score(y_test, y_pred_log):.4f}")
print(f"Recall:   {recall_score(y_test, y_pred_log):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_log):.4f}\n")

print("--- DESEMPENHO: ÁRVORE DE DECISÃO ---")
print(f"Acurácia: {accuracy_score(y_test, y_pred_tree):.4f}")
print(f"Precisão: {precision_score(y_test, y_pred_tree):.4f}")
print(f"Recall:   {recall_score(y_test, y_pred_tree):.4f}")
print(f"F1-Score: {f1_score(y_test, y_pred_tree):.4f}") 