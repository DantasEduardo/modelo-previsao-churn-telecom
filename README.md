# Previsão de Churn em Telecomunicações

Projeto desenvolvido no contexto do **Tech Challenge — Fase 1 (Pós-Tech)** para estudar e construir um fluxo de classificação de churn: análise exploratória, experimentação e avaliação de modelos clássicos, disponibilização de inferência por API e documentação das limitações da solução.

O problema de negócio proposto é apoiar uma operadora de telecomunicações na identificação de clientes com maior risco estimado de cancelamento, de modo a **priorizar ações de retenção**. A predição representa risco, não causalidade nem garantia de cancelamento futuro.

> **Status:** projeto acadêmico/experimental. A documentação e os artefatos registram decisões e resultados experimentais, mas não constituem validação de produção. O uso operacional depende das validações adicionais descritas no Model Card.

## Objetivos

- Conhecer a base Telco Customer Churn e documentar qualidade, distribuição e associações relevantes.
- Estabelecer uma referência com Regressão Logística e comparar famílias de modelos, incluindo Random Forest e `MLPClassifier`.
- Selecionar um candidato considerando desempenho preditivo, calibração, capacidade de priorização e custo de implantação.
- Separar experimentação em notebooks do código de treino e inferência reutilizável.
- Expor inferência por uma API FastAPI e validar o comportamento com testes automatizados e benchmark HTTP.
- Registrar limitações, riscos por grupo e recomendações de monitoramento.

## Visão da solução

```text
                    Dataset Telco Customer Churn (XLSX)
                                  |
                    +-------------+-------------+
                    |                           |
              notebooks/                    iac/
          EDA e experimentos          S3 + Glue Catalog + ECR
                    |                           |
          seleção experimental                  |
                    |                           |
             training_model/ <------------------+
          treino configurável, avaliação,
          quality gates e artefatos
                    |
             model.joblib / model.tar.gz
                    |
                 app/
            FastAPI + adaptador
                    |
          /ping e /invocations
                    |
              benchmark/
          latência, vazão e erros
```

O diagrama representa os componentes do repositório; não significa que todos sejam executados automaticamente em uma única implantação. A infraestrutura AWS e o treino remoto dependem de credenciais, parâmetros e recursos configurados no ambiente.

## Estrutura do repositório

| Pasta/arquivo | Responsabilidade |
|---|---|
| `app/` | API FastAPI, validação do payload, carregamento do artefato, logging e testes. |
| `benchmark/` | Cliente de carga HTTP e notebook de análise dos resultados. |
| `data/` | Dataset de entrada utilizado no projeto. |
| `docs/` | ML Canvas, métricas de negócio e Model Card. |
| `iac/` | Provisionamento com Boto3/CloudFormation, ingestão S3 e tabelas do Glue Catalog. |
| `notebooks/` | EDA, baseline, experimentos de Random Forest e MLP e decisão experimental de implantação. |
| `training_model/` | Treinamento configurável por YAML, avaliação, quality gates e integração S3/SageMaker. |
| `.github/workflows/` | Workflows de CI, IaC, promoção, treino/avaliação e publicação da imagem. |

Cada diretório possui um README com instruções e detalhes próprios.

## Dados e problema de classificação

A base utilizada é o **IBM Telco Customer Churn**, com uma linha por cliente e variável-alvo binária `Churn Value`/`churn_value` (1 = churn; 0 = permaneceu). A documentação experimental registra 7.043 registros e prevalência de churn próxima de 26,5%.

As variáveis usadas pelo pipeline de treinamento configurado estão divididas em:

- Numéricas: `tenure_months`, `monthly_charges`, `total_charges`.
- Categóricas: `gender`, `senior_citizen`, `partner`, `dependents`, `phone_service`, `multiple_lines`, `internet_service`, `online_security`, `online_backup`, `device_protection`, `tech_support`, `streaming_tv`, `streaming_movies`, `contract`, `paperless_billing`, `payment_method`.

Colunas que possam revelar o resultado ou informação posterior ao cancelamento, como `churn_reason`, `churn_score` e `cltv`, são excluídas do conjunto de atributos do treinamento configurado. O código de treino também possui uma proteção por padrões de nomes para evitar parte desses casos.

## Modelagem e decisão experimental

Os notebooks documentam a EDA, um baseline de Regressão Logística, experimentos com Random Forest e MLP e uma etapa de comparação mais ampla. As métricas priorizam qualidade de ranking e capacidade de priorização, incluindo Average Precision (AP), ROC-AUC e precisão no ponto de recall definido; Brier e ECE apoiam a avaliação de calibração.

O Model Card registra a recomendação experimental de **Regressão Logística com splines nas variáveis numéricas (LR splines)**. A recomendação não decorre de superioridade preditiva inequívoca: MLP, LR splines e Random Forest apresentaram resultados próximos na validação descrita. A escolha registrada considera também custo de implantação e uma regra de equivalência prática. Consulte [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) para métricas, protocolo, riscos e limitações completos.

A configuração de treinamento automatizado em `training_model/config_train.yaml` também representa LR splines, mas o resultado de uma nova execução depende dos dados, versões, parâmetros e ambiente efetivamente utilizados.

## Tecnologias

- Python 3.12
- pandas, NumPy, scikit-learn, joblib e PyYAML
- FastAPI, Pydantic e Uvicorn
- Pytest e pytest-cov
- Boto3 e AWS CloudFormation
- Amazon S3, AWS Glue Data Catalog, Amazon ECR e Amazon SageMaker (quando habilitados)
- Docker e GitHub Actions

As dependências são separadas por componente. Consulte os arquivos `requirements.txt` dentro de cada pasta.

## Execução local

### 1. Clonar e preparar ambiente

```bash
git clone <URL_DO_REPOSITORIO>
cd modelo-previsao-churn-telecom
python -m venv .venv
```

Ative o ambiente virtual conforme seu sistema operacional e instale as dependências do componente que deseja executar. Por exemplo, para API e testes:

```bash
cd app
python -m pip install -r requirements-test.txt
```

### 2. Executar os notebooks

Instale `notebooks/requirements.txt`, inicie Jupyter e abra os notebooks na ordem indicada em [`notebooks/README.md`](notebooks/README.md).

### 3. Executar os testes da API

A partir da pasta `app/`:

```bash
pytest
pytest --cov=. --cov-report=term-missing
```

### 4. Executar a API

A API precisa encontrar o artefato `model.joblib`. Por padrão, o adaptador procura o arquivo em `/opt/ml/model`; localmente, configure `SM_MODEL_DIR` e, se necessário, `MODEL_FILENAME`.

Exemplo, a partir de `app/`:

```bash
# Ajuste o caminho para o diretório que contém model.joblib
export SM_MODEL_DIR="/caminho/para/modelo"
uvicorn entrypoint.server:app --host 0.0.0.0 --port 8080
```

No PowerShell:

```powershell
$env:SM_MODEL_DIR = "C:\caminho\para\modelo"
uvicorn entrypoint.server:app --host 0.0.0.0 --port 8080
```

A API implementa os endpoints compatíveis com o contrato de inferência do SageMaker: `GET /ping` e `POST /invocations`. O endpoint de inferência recebe um objeto JSON com as 19 features descritas em [`app/README.md`](app/README.md).

### 5. Executar o benchmark

Com a API em execução, instale `requests` no ambiente e, a partir de `benchmark/`, execute:

```bash
python benchmark.py --url http://localhost:8080/invocations --payload payload.json --requests 1000 --concurrency 5 --warmup 5
```

Os relatórios CSV e JSON são gravados em `benchmark/results/` por padrão.

## Infraestrutura AWS

A pasta `iac/` usa Boto3 para orquestrar templates CloudFormation. O fluxo provisiona os recursos de fundação (bucket S3 e repositório ECR), executa a ingestão do dataset em Parquet e cria o database/tabelas do Glue Catalog. A execução exige credenciais AWS válidas, permissões IAM adequadas, região e nome de bucket globalmente disponível.

O treino pode ler a tabela SOT do Glue e, se habilitado no YAML, enviar o pacote do modelo ao S3 e criar um recurso Model no SageMaker. Isso não cria, por si só, um SageMaker Endpoint nem publica um serviço em produção.

Consulte [`iac/README.md`](iac/README.md) e [`training_model/README.md`](training_model/README.md) antes de executar recursos que possam gerar custos.

## CI/CD

Os workflows em `.github/workflows/` organizam verificações e promoção entre branches. O pipeline depende de variáveis e secrets configurados no GitHub, incluindo comandos de IaC e treino, credenciais AWS e informações do repositório ECR. A existência dos workflows não garante que estejam prontos para execução sem essa configuração.

## Documentação complementar

- [ML Canvas](docs/ML_CANVAS.md)
- [Métricas de Negócio](docs/METRICAS_NEGOCIO.md)
- [Model Card](docs/MODEL_CARD.md)

## Escopo e limitações

O dataset é um retrato tabular sem dimensão temporal; a validação aleatória/estratificada não demonstra desempenho em períodos futuros. O modelo estima risco, não o efeito de uma intervenção de retenção. Há diferenças de desempenho e de distribuição de scores entre grupos documentadas no Model Card, que também recomenda avaliação de atributos pessoais, validação temporal, monitoramento e revisão humana antes de qualquer uso operacional.

Este repositório atende a um projeto acadêmico e de engenharia experimental. Não deve ser interpretado como recomendação para automatizar decisões comerciais ou restringir serviços.
