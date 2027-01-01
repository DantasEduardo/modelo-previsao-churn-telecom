# Infraestrutura e Ingestão — `iac/`

O componente `iac/` provisiona recursos AWS usando **Boto3 para orquestrar templates AWS CloudFormation** e executa a ingestão do dataset Telco Customer Churn para o Amazon S3 em formato Parquet. Em seguida, os templates criam o database e as tabelas do AWS Glue Data Catalog.

## Recursos provisionados

| Stack | Recursos/objetivo |
|---|---|
| `FoundationStack` | Bucket S3 de dados e repositório ECR para a imagem de inferência. O template configura versionamento, criptografia SSE-S3, bloqueio de acesso público e política que nega transporte sem TLS no bucket. |
| `CatalogStack` | Database do Glue Catalog e tabelas externas Parquet para representações SOR e SOT. |

Os templates estão em `infrastructure/templates/`. O código usa change sets do CloudFormation para criação/atualização e aguarda a conclusão das operações.

## Estrutura

```text
iac/
├── config.py
├── main.py
├── infrastructure/
│   ├── cloudformation_deployer.py
│   └── templates/
│       ├── foundation.yaml
│       └── catalog.yaml
├── pipeline/
│   ├── ingestion/
│   │   ├── base_ingestion.py
│   │   └── telco_customer_churn.py
│   ├── stages/
│   │   └── ingestion_stage.py
│   └── utils/
│       ├── parquet_converter.py
│       └── s3_uploader.py
└── requirements.txt
```

- `config.py`: nomes padrão, região e caminhos dos templates.
- `main.py`: CLI/orquestrador do processo.
- `CloudFormationDeployer`: valida templates, cria change sets, executa e obtém outputs.
- `TelcoCustomerChurnIngestion`: extrai XLSX, normaliza nomes e tipos e valida identificadores.
- `IngestionStage`: coordena transformação, conversão e upload SOR/SOT.
- `ParquetConverter` e `S3Uploader`: conversão Parquet e operações S3.

## Fluxo de execução

1. Cria/atualiza `FoundationStack`, a menos que `--skip-foundation` seja informado.
2. Lê `data/telco_customer_churn.xlsx` por meio de `TelcoCustomerChurnIngestion`.
3. Converte a coluna `Total Charges` para numérico, tratando valores vazios como ausentes.
4. Gera duas representações Parquet:
   - **SOR:** dados de origem com tipos/valores tratados para armazenamento;
   - **SOT:** nomes de colunas em `snake_case` e normalização de tipos.
5. Envia os arquivos ao S3 e grava um manifesto JSON em `metadata/telco_customer_churn.json`.
6. Cria/atualiza `CatalogStack`, a menos que `--skip-catalog` seja informado.

Chaves S3 definidas pela ingestão:

```text
data/telco_customer_churn/sor/telco_customer_churn_sor.parquet
data/telco_customer_churn/sot/telco_customer_churn_sot.parquet
metadata/telco_customer_churn.json
```

A tabela SOT padroniza os campos para nomes como `tenure_months`, `monthly_charges`, `total_charges` e `churn_value`, utilizados pelo treinamento.

## Pré-requisitos

- Python 3.12 recomendado para manter consistência com os demais componentes.
- Conta AWS e credenciais configuradas pela cadeia padrão do Boto3 (variáveis de ambiente, perfil AWS ou role).
- Permissões para CloudFormation, S3, ECR e Glue, além de permissões auxiliares necessárias para criar os recursos dos templates.
- Bucket S3 com nome globalmente único.
- Arquivo `data/telco_customer_churn.xlsx` na localização esperada pelo processo.

Instale as dependências a partir de `iac/`:

```bash
python -m pip install -r requirements.txt
```

## Configuração

Os valores padrão estão em `config.py` e podem ser sobrescritos por argumentos CLI. Entre os padrões do código:

| Configuração | Padrão |
|---|---|
| Região | `AWS_REGION`, `AWS_DEFAULT_REGION` ou `us-east-1` |
| Bucket | `rm379519-data` |
| Repositório ECR | `telco-customer-churn` |
| Database Glue | `telco_customer_churn` |
| Tabela SOR | `tb_telco_customer_churn_sor` |
| Tabela SOT | `tb_telco_customer_churn_sot` |
| Stack de fundação | `FoundationStack` |
| Stack do catálogo | `CatalogStack` |

O nome padrão do bucket deve ser substituído se já estiver em uso ou não for adequado à conta. Evite versionar credenciais, tokens ou chaves.

## Execução

O `main.py` usa caminhos de dataset relativos ao diretório de execução. Execute a partir da pasta `iac/`, onde `../data/telco_customer_churn.xlsx` aponta para o arquivo do projeto:

```bash
cd iac
python main.py --region us-east-1 --bucket-name NOME_GLOBALMENTE_UNICO
```

Opções principais:

```bash
python main.py --help
```

| Argumento | Efeito |
|---|---|
| `--region` | Região AWS. |
| `--bucket-name` | Nome do bucket de dados. |
| `--ecr-repository-name` | Nome do repositório ECR. |
| `--database-name` | Database do Glue Catalog. |
| `--sor-table-name` / `--sot-table-name` | Nomes das tabelas. |
| `--foundation-stack-name` / `--catalog-stack-name` | Nomes das stacks. |
| `--log-level` | `DEBUG`, `INFO`, `WARNING` ou `ERROR`. |
| `--overwrite` | Sobrescreve os objetos SOR/SOT existentes. |
| `--skip-catalog` | Não executa a stack do Glue Catalog. |
| `--skip-foundation` | Não executa a stack de fundação. |

**Atenção:** `--skip-foundation` não pula a ingestão. O bucket informado precisa existir e ser acessível. `--skip-catalog` pula somente a criação/atualização do catálogo.

## Idempotência e sobrescrita

Por padrão, `IngestionStage` verifica a existência dos objetos SOR e SOT e evita nova carga se encontrar um deles. Com `--overwrite`, a ingestão é executada novamente e os objetos são enviados para as mesmas chaves. A política de versionamento do bucket, quando provisionado pelo template, mantém versões anteriores.

## Segurança, custos e limpeza

- O template configura criptografia, bloqueio de acesso público e negação de requisições sem TLS no bucket.
- O ECR é configurado com scan-on-push e tags imutáveis.
- O deploy exige permissões IAM para criar/atualizar stacks e os recursos declarados. O deployer não cria uma role IAM em nome do usuário.
- S3, ECR, CloudFormation e Glue podem gerar custos. Revise os recursos e os outputs das stacks antes da execução.
- Os templates definem `DeletionPolicy: Retain` para bucket e repositório ECR; excluir a stack não implica necessariamente excluir esses recursos.

## Relação com treinamento

O treinamento pode ler a tabela `tb_telco_customer_churn_sot` por Glue/S3 Parquet ou Athena, conforme a configuração YAML em `training_model/`. O provisionamento de catálogo não executa treinamento automaticamente.
