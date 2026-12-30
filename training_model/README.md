# Treinamento Configurável — `training_model/`

Este componente implementa uma rotina de treinamento e avaliação de modelos de churn configurada por YAML. O objetivo é transformar a configuração experimental escolhida em uma execução reproduzível, gerar artefatos locais e, quando habilitado e aprovado, enviar o pacote ao Amazon S3 e registrar um recurso **Model** no SageMaker.

A rotina é separada dos notebooks: ela não executa as células exploratórias nem reproduz automaticamente todas as buscas históricas. O YAML é a interface de configuração para dados, features, família/hiperparâmetros, avaliação e destino AWS.

## Estrutura

```text
training_model/
├── train.py                 # CLI e orquestração do treino
├── config_train.yaml        # configuração padrão
├── exemplos/
│   ├── lr_splines.yaml
│   ├── mlp.yaml
│   └── random_forest.yaml
├── src/
│   ├── config.py            # parsing/validação do YAML e overrides
│   ├── data.py              # leitura e preparação de X/y
│   ├── models.py            # construção do pipeline de ML
│   ├── evaluation.py        # CV, métricas e quality gates
│   └── aws_io.py            # empacotamento, upload S3 e registro SageMaker
├── artifacts/               # diretório de saída criado em runtime
└── requirements.txt
```

## Fluxo de execução

1. Lê e valida o YAML; chaves desconhecidas e configurações inválidas são rejeitadas.
2. Define seeds de Python/NumPy e cria um identificador de execução.
3. Lê dados localmente (`--local-data`) ou a partir de uma fonte Glue configurada.
4. Prepara features e alvo e aplica verificações de quantidade mínima de linhas e padrões de atributos proibidos.
5. Divide os dados em treino/teste de forma estratificada.
6. Opcionalmente executa validação cruzada no conjunto de treino.
7. Ajusta o pipeline e avalia o conjunto de teste.
8. Executa quality gates. Se algum gate reprovar, grava os relatórios e encerra com código 2, sem enviar artefatos à AWS.
9. Se aprovado, em `--dry-run` ou com AWS desabilitada, mantém os artefatos localmente.
10. Caso contrário, empacota o modelo e metadados, envia o pacote/relatórios ao S3 e, se configurado, cria um recurso Model no SageMaker.

## Pré-requisitos e instalação

- Python 3.12 recomendado.
- Dependências listadas em `requirements.txt`.
- Para leitura remota, permissões de leitura no Glue/S3 e, se aplicável, execução de Athena e acesso ao bucket de resultados.
- Para publicação, permissões de upload no bucket e de criação de Model no SageMaker, além de role de execução e imagem de inferência válidas.

A partir desta pasta:

```bash
cd training_model
python -m pip install -r requirements.txt
```

## Executar localmente

O arquivo padrão é `config_train.yaml`. Para executar o treino usando um arquivo local:

```bash
python train.py \
  --config config_train.yaml \
  --local-data ../data/telco_customer_churn.xlsx \
  --dry-run
```

`--dry-run` executa leitura, preparação, treino e avaliação, mas não envia os artefatos à AWS. O diretório configurado em `run.output_dir` (padrão `artifacts/`) é criado automaticamente.

Para visualizar os parâmetros disponíveis:

```bash
python train.py --help
```

## Configurações de exemplo

| YAML | Modelo | Observação |
|---|---|---|
| `exemplos/lr_splines.yaml` | Regressão Logística com splines | Configuração explícita do candidato LR splines. |
| `exemplos/mlp.yaml` | `MLPClassifier` | MLP com normalização por quantis e arquitetura configurada no arquivo. |
| `exemplos/random_forest.yaml` | Random Forest | Configuração de referência para Random Forest. |

Exemplo de execução do YAML de MLP sem publicar na AWS:

```bash
python train.py --config exemplos/mlp.yaml \
  --local-data ../data/telco_customer_churn.xlsx \
  --dry-run
```

### Sobrescritas via CLI

O argumento `--set` aceita caminho de chave e valor em YAML e pode ser repetido:

```bash
python train.py \
  --config exemplos/lr_splines.yaml \
  --set model.params.C=0.5 \
  --set evaluation.cv.n_splits=3 \
  --local-data ../data/telco_customer_churn.xlsx \
  --dry-run
```

Use overrides com cautela e registre-os junto dos resultados para manter rastreabilidade.

## Dados e features

A configuração padrão utiliza a tabela Glue `telco_customer_churn.tb_telco_customer_churn_sot`, com método `s3_parquet`. As configurações de exemplo mostram também leitura via Athena. Para execução local, `--local-data` aceita arquivos CSV, Parquet ou XLSX conforme a implementação de leitura.


## Avaliação e quality gates

A avaliação calcula métricas de ranking e calibração. Na configuração padrão, os parâmetros incluem:

| Parâmetro | Valor padrão |
|---|---:|
| Test size | 20% |
| CV | 5 folds, 1 repetição, habilitada |
| Recall floor | 0,80 |
| ROC-AUC mínimo | 0,80 |
| Average Precision mínima | 0,60 |
| ECE máximo | 0,05 |
| Refit em todos os dados | `false` |

Se qualquer gate falhar, o treino grava os resultados e retorna **código de saída 2**. A integração com AWS não é executada nessa condição. Código 1 indica erro de configuração/execução; código 0 indica execução concluída.

Os thresholds são parâmetros de governança e devem ser justificados para o caso de uso. Não representam uma aprovação universal para produção.

## Artefatos locais

Cada execução cria uma subpasta por `run_id` dentro de `run.output_dir`, contendo, conforme a execução:

| Arquivo | Conteúdo |
|---|---|
| `model.joblib` | Pipeline/modelo serializado. |
| `metrics.json` | Métricas de teste e resumo de CV. |
| `metadata.json` | Tipo/versão do modelo, features, parâmetros, dados, métricas, status, ambiente e informações de registro quando existentes. |
| `config.resolved.yaml` | Configuração final após overrides. |
| `model.tar.gz` | Pacote para SageMaker, criado no fluxo de publicação AWS. |

O `metadata.json` inclui status `approved` ou `rejected`, lista de gates reprovados, métricas e informações do ambiente. O workflow de promoção espera um relatório `artifacts/model-evaluation.json` com campos de aprovação e referências AWS; verifique se o comando de treino configurado no GitHub Actions gera esse contrato no caminho esperado.

## Integração AWS

Quando `aws.enabled` estiver ativo e os gates forem aprovados, o fluxo:

1. cria um `model.tar.gz` com `model.joblib`, `metadata.json` e eventuais arquivos extras;
2. envia o pacote e relatórios ao bucket configurado;
3. opcionalmente chama `CreateModel` no SageMaker, apontando para a imagem ECR e para o pacote no S3.

**Importante:** criar um recurso SageMaker Model não cria um Endpoint, não configura autoscaling e não publica automaticamente uma API acessível. A imagem de inferência deve ser compatível com as versões de bibliotecas usadas para serializar/carregar o modelo. O adaptador da API procura `model.joblib` no diretório de modelo.

As configurações de exemplo usam placeholders de ambiente para valores como região, bucket, role, URI de imagem e destino de resultados Athena. Configure-os no ambiente/CI antes de uma execução remota. Não publique ARNs, credenciais ou valores de conta em repositórios públicos sem avaliar a exposição.

## Uso no GitHub Actions

O workflow `promotion.yml` executa treino e avaliação em uma PR de release para `main`. Ele depende da variável `TRAIN_COMMAND` e de credenciais AWS configuradas nos secrets/variables do repositório. O workflow valida a existência de `artifacts/model-evaluation.json`, exige `approved: true` e campos `training_job_name` e `model_s3_uri`.

A CLI atual grava seus arquivos sob `run.output_dir/<run_id>/` e a integração SageMaker cria um recurso Model, não um Training Job. Portanto, o comando/adapter de CI precisa produzir explicitamente o contrato esperado pelo workflow, ou o workflow precisa ser alinhado aos artefatos reais da CLI antes de ser considerado operacional. Esta documentação registra a diferença para evitar assumir uma integração que o código não implementa automaticamente.

## Cuidados

- Não use o conjunto de teste repetidamente para selecionar hiperparâmetros.
- Registre versões, seeds, parâmetros, fonte dos dados e commit.
- Verifique a compatibilidade de versões entre treinamento e inferência.
- Avalie validação temporal, calibração e desempenho por grupo antes de uso operacional.
- Não interprete probabilidade como efeito causal de retenção.
- Revise custos e permissões AWS antes de habilitar publicação.
