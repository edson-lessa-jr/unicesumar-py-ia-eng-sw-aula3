# Pacote de Exemplos - Aula 3: Deploy, Escalabilidade e MLOps

Este repositório contém o código-fonte de apoio para o livro "Python e Inteligência Artificial no Contexto da Engenharia de Software", de Edson Orivaldo Lessa Junior.

Este pacote contém exemplos reprodutíveis para os alunos, alinhados com a Aula 3.

## Arquivos

- `requirements.txt`
  Lista de dependências mínimas para rodar os exemplos.

- `01_drift_ks_test.ipynb`
  Notebook que demonstra detecção de Data Drift usando o KS-test (`scipy.stats.ks_2samp`)
  com dados sintéticos de treino vs produção.

- `02_api_fastapi_modelo_fake.py`
  API simples em FastAPI, expondo um endpoint `/predict` que calcula um `fraud_score` com base
  em um modelo fake.

- `03_mlflow_exemplo_basico.py`
  Script que treina um modelo de regressão linear com dados sintéticos e registra métrica e modelo
  usando MLflow.

## Como preparar o ambiente

```bash
python -m venv venv
source venv/bin/activate  # Linux / Mac
# ou
venv\\Scripts\\activate   # Windows

pip install -r requirements.txt
```

## 1. Data Drift (KS-test)

- Abrir `01_drift_ks_test.ipynb` em Jupyter/Colab.
- Executar todas as células.
- Observar KS Statistic, p-value e o gráfico das distribuições.

## 2. API FastAPI (modelo fake)

```bash
uvicorn 02_api_fastapi_modelo_fake:app --reload --port 8000
```

- Acessar `http://127.0.0.1:8000/docs` para testar o endpoint `/predict`.

## 3. MLflow

```bash
python 03_mlflow_exemplo_basico.py
mlflow ui
```

- Acessar `http://127.0.0.1:5000` para visualizar experimentos, métricas e modelo.
