"""Treinamento e avaliação dos modelos (K-Means, classificação e regressão).
Gera os arquivos em modelos/ usados pela aplicação (app.py).
Execute: python treinamento.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             mean_absolute_error, mean_squared_error,
                             silhouette_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

BASE = Path(__file__).parent
OUT = BASE / "modelos"
OUT.mkdir(exist_ok=True)

# ---------------- 1. Preparação dos dados ----------------
df = pd.read_csv(BASE / "customer_support_tickets.csv")
df["First Response Time"] = pd.to_datetime(df["First Response Time"])
df["Time to Resolution"] = pd.to_datetime(df["Time to Resolution"])
df["resolution_time_hours"] = (
    df["Time to Resolution"] - df["First Response Time"]
).dt.total_seconds() / 3600.0

counts = df["Customer Email"].value_counts().rename("customer_ticket_count")
df = df.merge(counts, left_on="Customer Email", right_index=True)
df["priority_num"] = df["Ticket Priority"].map(
    {"Low": 1, "Medium": 2, "High": 3, "Critical": 4})
df["customer_satisfaction_score"] = df["Customer Satisfaction Rating"]

dfv = df.dropna(subset=["resolution_time_hours", "customer_satisfaction_score",
                        "priority_num"]).copy()
dfv = dfv[dfv["resolution_time_hours"] >= 0]
print(f"Registros brutos: {len(df)} | válidos: {len(dfv)}")

metricas = {"registros_brutos": int(len(df)), "registros_validos": int(len(dfv))}

# ---------------- 2. K-Means (K=3 x K=4) ----------------
F_KM = ["customer_ticket_count", "resolution_time_hours", "priority_num",
        "customer_satisfaction_score"]
sc_km = StandardScaler()
Xs = sc_km.fit_transform(dfv[F_KM])
metricas["silhouette"] = {}
modelos_km = {}
for k in (3, 4):
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xs)
    metricas["silhouette"][f"K={k}"] = round(float(silhouette_score(Xs, km.labels_)), 4)
    modelos_km[k] = km
print("Silhouette:", metricas["silhouette"])

km = modelos_km[3]  # deploy: K=3
centros = pd.DataFrame(sc_km.inverse_transform(km.cluster_centers_), columns=F_KM)
# nomes definidos pelas características dos centros (não pelo número do cluster)
alta = centros["customer_ticket_count"].idxmax()
resto = centros.drop(index=alta)
risco = resto["customer_satisfaction_score"].idxmin()
rotina = [i for i in range(3) if i not in (alta, risco)][0]
perfis = {
    int(alta): {"nome": "Alta demanda / recorrência",
                "acao": "Atendimento dedicado e treinamento de manuseio/calibração dos dosadores."},
    int(risco): {"nome": "Em risco / insatisfeito",
                 "acao": "Plano de ação imediato e contato proativo para mitigar o risco de perda."},
    int(rotina): {"nome": "Rotina / satisfeito",
                  "acao": "Operação padrão; pode ser atendido por qualquer técnico."},
}
metricas["clusters"] = {
    str(i): {**perfis[i], "n": int((km.labels_ == i).sum()),
             "centro": {c: round(float(centros.loc[i, c]), 2) for c in F_KM}}
    for i in range(3)}
print(centros.round(2))

joblib.dump(sc_km, OUT / "scaler_kmeans.joblib")
joblib.dump(km, OUT / "kmeans.joblib")
json.dump(perfis, open(OUT / "perfis_clusters.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

# ---------------- 3. Classificação (alta prioridade) ----------------
dfv["is_high_priority"] = (dfv["priority_num"] >= 3).astype(int)
F_CL = ["customer_ticket_count", "resolution_time_hours",
        "customer_satisfaction_score"]
Xtr, Xte, ytr, yte = train_test_split(dfv[F_CL], dfv["is_high_priority"],
                                      test_size=0.2, random_state=42,
                                      stratify=dfv["is_high_priority"])
sc_cl = StandardScaler().fit(Xtr)            # fit só no treino
Xtr_s, Xte_s = sc_cl.transform(Xtr), sc_cl.transform(Xte)

modelos_cl = {
    "Regressão Logística": LogisticRegression(random_state=42),
    "Árvore (profundidade 3)": DecisionTreeClassifier(max_depth=3, random_state=42),
    "Árvore (profundidade 6)": DecisionTreeClassifier(max_depth=6, random_state=42),
}
metricas["classificacao"] = {}
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (nome, m) in zip(axes, modelos_cl.items()):
    m.fit(Xtr_s, ytr)
    pred = m.predict(Xte_s)
    rep = classification_report(yte, pred, output_dict=True, zero_division=0,
                                target_names=["Rotina", "Alta prioridade"])
    metricas["classificacao"][nome] = {
        k: {m_: round(v, 4) for m_, v in d.items()} if isinstance(d, dict) else round(d, 4)
        for k, d in rep.items()}
    print(f"\n=== {nome} ===")
    print(classification_report(yte, pred, zero_division=0,
                                target_names=["Rotina", "Alta prioridade"]))
    ConfusionMatrixDisplay.from_predictions(
        yte, pred, display_labels=["Rotina", "Alta"], ax=ax, colorbar=False)
    ax.set_title(nome)
fig.tight_layout()
fig.savefig(OUT / "matrizes_confusao.png", dpi=130)

tree = modelos_cl["Árvore (profundidade 3)"]   # deploy (explicável)
print(export_text(tree, feature_names=F_CL))
joblib.dump(sc_cl, OUT / "scaler_classificacao.joblib")
joblib.dump(tree, OUT / "arvore_prioridade.joblib")

# ---------------- 4. Regressão (tempo de resolução) ----------------
F_RG = ["customer_ticket_count", "priority_num", "customer_satisfaction_score"]
Xtr, Xte, ytr, yte = train_test_split(dfv[F_RG], dfv["resolution_time_hours"],
                                      test_size=0.2, random_state=42)
sc_rg = StandardScaler().fit(Xtr)
lin = LinearRegression().fit(sc_rg.transform(Xtr), ytr)
pred = lin.predict(sc_rg.transform(Xte))
metricas["regressao"] = {
    "MAE": round(float(mean_absolute_error(yte, pred)), 2),
    "RMSE": round(float(np.sqrt(mean_squared_error(yte, pred))), 2),
    "media_real": round(float(dfv["resolution_time_hours"].mean()), 2)}
print("Regressão:", metricas["regressao"])
plt.figure(figsize=(5, 5))
plt.scatter(yte, pred, alpha=0.4, s=14)
lim = [0, max(yte.max(), pred.max())]
plt.plot(lim, lim, "r--", label="Previsão perfeita")
plt.xlabel("Real (h)"); plt.ylabel("Previsto (h)"); plt.legend()
plt.title("Regressão: real x previsto"); plt.tight_layout()
plt.savefig(OUT / "regressao_real_vs_previsto.png", dpi=130)

json.dump(metricas, open(OUT / "metricas.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("\nArquivos salvos em", OUT)
