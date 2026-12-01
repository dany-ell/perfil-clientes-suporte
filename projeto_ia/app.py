import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODELOS = Path(__file__).parent / "modelos"
PRIORIDADES = {"Baixa": 1, "Media": 2, "Alta": 3, "Critica": 4}


@st.cache_resource
def carregar():
    return {
        "sc_km": joblib.load(MODELOS / "scaler_kmeans.joblib"),
        "km": joblib.load(MODELOS / "kmeans.joblib"),
        "sc_cl": joblib.load(MODELOS / "scaler_classificacao.joblib"),
        "tree": joblib.load(MODELOS / "arvore_prioridade.joblib"),
        "perfis": {int(k): v for k, v in json.load(
            open(MODELOS / "perfis_clusters.json", encoding="utf-8")).items()},
    }


st.set_page_config(page_title="Perfil de Clientes - Suporte Técnico")
st.title("Perfil de clientes do suporte tecnico")
st.write(
    "Informe o historico de atendimento de um cliente para descobrir **a qual perfil "
    "ele pertence** (K-Means, 3 grupos) e se o chamado tende a ser de **alta "
    "prioridade** (Arvore de Decisao). Ferramenta de apoio para gestores e tecnicos "
    "da Mustang Pluron."
)

m = carregar()

with st.form("entrada"):
    c1, c2 = st.columns(2)
    with c1:
        n_chamados = st.number_input(
            "Chamados abertos pelo cliente (quantidade)", value=1, step=1,
            help="Total de chamados do cliente no periodo. Inteiro, de 1 a 50.")
        horas = st.number_input(
            "Tempo de resolucao (horas)", value=8.0, step=0.5,
            help="Horas entre a primeira resposta e a resolucao. De 0 a 72.")
    with c2:
        prioridade = st.selectbox("Prioridade do chamado", list(PRIORIDADES), index=1)
        nota = st.slider("Nota de satisfacao (1 a 5)", 1, 5, 3)
    enviar = st.form_submit_button("Analisar cliente")

if enviar:
    erros = []
    if not 1 <= n_chamados <= 50:
        erros.append("A quantidade de chamados deve estar entre 1 e 50.")
    if not 0 <= horas <= 72:
        erros.append("O tempo de resolucao deve estar entre 0 e 72 horas.")
    if erros:
        for e in erros:
            st.error(e)
    else:
        prio = PRIORIDADES[prioridade]
        x_km = pd.DataFrame([[n_chamados, horas, prio, nota]], columns=[
            "customer_ticket_count", "resolution_time_hours", "priority_num",
            "customer_satisfaction_score"])
        cluster = int(m["km"].predict(m["sc_km"].transform(x_km))[0])
        perfil = m["perfis"][cluster]
        st.subheader(f"Perfil: {perfil['nome']}")
        st.info(f"**Acao sugerida:** {perfil['acao']}")

        #sem a prioridade, que e o alvo
        x_cl = pd.DataFrame([[n_chamados, horas, nota]], columns=[
            "customer_ticket_count", "resolution_time_hours",
            "customer_satisfaction_score"])
        proba = m["tree"].predict_proba(m["sc_cl"].transform(x_cl))[0][1]
        st.metric("Probabilidade estimada de alta prioridade", f"{proba:.0%}")

