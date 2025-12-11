# 📈 End-to-End ML Pipeline: Stock Prediction

Este projeto é uma implementação completa de um pipeline de **Engenharia de Dados** e **Machine Learning (MLOps)**. Ele automatiza o fluxo de ingestão, processamento e modelagem de dados financeiros, utilizando práticas modernas de versionamento de experimentos.

![Dashboard do MLflow](dashboard_mlflow.png)
*Painel de controle do MLflow demonstrando o rastreamento de métricas e versionamento de modelos.*

## 🚀 Visão Geral do Projeto

O objetivo é criar um sistema resiliente que prevê o fechamento de ações (Target D+1) com base em histórico financeiro. O pipeline foi desenhado para ser modular e escalável.

### Arquitetura de Dados
1.  **Camada Bronze (Ingestão):** Extração de dados da API pública (Yahoo Finance) e persistência bruta em banco relacional (SQL). Inclui mecanismo de *fallback* para dados sintéticos em caso de falha de rede/SSL.
2.  **Camada Silver (Processamento):** Leitura do SQL, limpeza de dados e *Feature Engineering* (Criação de Médias Móveis de 7 e 21 dias). Armazenamento em formato colunar otimizado (**Parquet**).
3.  **Camada Gold (ML & MLOps):** Treinamento de modelo regressivo (*Random Forest*) com rastreamento automático de hiperparâmetros e métricas via **MLflow**.

## 🛠️ Tech Stack

* **Linguagem:** Python 3.10
* **Orquestração:** Script Modular (`main.py`)
* **Engenharia de Dados:** Pandas, SQLAlchemy, FastParquet
* **Machine Learning:** Scikit-Learn
* **Experiment Tracking:** MLflow
* **Fonte de Dados:** YFinance API

## 📂 Estrutura do Projeto

```text
pipeline_financeiro/
├── data/
│   ├── raw/           # Banco SQLite (Camada Bronze)
│   └── processed/     # Arquivos Parquet (Camada Silver)
├── mlruns/            # Artefatos e registros do MLflow
├── src/
│   ├── etl.py         # Scripts de Extração e Transformação
│   └── train.py       # Script de Treinamento e Log
├── main.py            # Ponto de entrada (Orquestrador)
├── requirements.txt   # Dependências do projeto
└── README.md          # Documentação