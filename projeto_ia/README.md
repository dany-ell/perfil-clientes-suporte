# Perfil de Clientes do Suporte Técnico (Mustang Pluron)

Disciplina: Tópicos Avançados em Inteligência Artificial — Prof. Dr. Márcio Andrey Teixeira

**Integrantes:** Danyell da Silva Hervano — (descrever contribuição; incluir demais integrantes, se houver)

**Link da aplicação:** COLE_AQUI_O_LINK_DO_STREAMLIT

## O que faz
Recebe o histórico de um cliente (chamados, tempo de resolução, prioridade, nota) e informa
o perfil (K-Means, K=3) e a probabilidade de alta prioridade (Árvore de Decisão).

## Como executar
```bash
pip install -r requirements.txt
python treinamento.py     # treina, avalia e salva os modelos em modelos/
streamlit run app.py      # abre a aplicação
```

## Arquivos
- `treinamento.py` – preparação, treino, comparação (K=3 x K=4; regressão logística x árvores) e métricas
- `app.py` – aplicação Streamlit (somente inferência)
- `modelos/` – modelos e scalers salvos (.joblib), métricas.json e gráficos
- `customer_support_tickets.csv` – dataset: https://www.kaggle.com/datasets/suraj520/customer-support-ticket-dataset
- `preparacaoDados.py`, `comparacao_modelos.py` – versões exploratórias iniciais
- `requirements.txt` – dependências com versões

## Casos de teste
Ver seção de testes do relatório (entradas, resultados e capturas de tela).
