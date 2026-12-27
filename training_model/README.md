# Treino de modelos de churn: Glue → S3 → SageMaker, via GitHub Actions

Um único comando treina, avalia e registra qualquer modelo descrito em um YAML:

```
Glue Catalog (tabela) ──Athena──▶ pandas ──▶ split + CV + teste ──▶ quality gates ──▶ model.tar.gz no S3 ──▶ SageMaker Model
                                                                         │ reprovou: exit 2, nada vai para a AWS
```

## 1. Estrutura

```
configs/train/            lr_splines.yaml · random_forest.yaml · mlp.yaml   (um YAML por modelo)
src/churn_model/          config.py · data.py · models.py · evaluation.py · aws_io.py · train.py
tests/                    40 testes (sem AWS; clientes boto3 simulados)
.github/workflows/train.yml
requirements-train.txt · pytest.ini
```

## 2. Uso

```bash
pip install -r requirements-train.txt
export PYTHONPATH=src

# desenvolvimento: dados locais, sem AWS (colunas são normalizadas para snake_case, como o Athena as expõe)
python -m churn_model.train --config configs/train/lr_splines.yaml --local-data data/telco_customer_churn.xlsx --dry-run

# sobrescrever um parâmetro sem editar o YAML
python -m churn_model.train --config configs/train/mlp.yaml --set model.params.alpha=0.1 --dry-run

# produção (lê do Glue, grava no S3, cria o Model no SageMaker): normalmente via GitHub Actions
python -m churn_model.train --config configs/train/lr_splines.yaml

```

**Códigos de saída:** `0` sucesso · `1` erro de configuração ou execução · `2` reprovado nos quality gates (nada é enviado à AWS).

## 3. Referência do YAML

| Seção | Chaves principais | Observação |
|---|---|---|
| `run` | `name`, `seed`, `output_dir` | `name` prefixa os nomes no S3 e no SageMaker (minúsculas, números, hífens) |
| `data.source` | `database`, `table`, `method` (`athena` ou `s3_parquet`), `athena.workgroup`, `athena.output_location`, `where`, `limit` | `athena` respeita partições e permissões; `s3_parquet` lê o Parquet direto do S3 e não aceita `where` |
| `data.target` | `column`, `positive_values` | aceita `1`, `"Yes"` etc. |
| `data.features` | `numeric`, `categorical` | lista **explícita**: o que não está aqui nunca entra no modelo |
| `data.guards` | `min_rows`, `forbidden_feature_patterns` | bloqueia colunas com `churn` ou `cltv` no nome (ex.: `churn_score`, `churn_reason`) |
| `model` | `type`, `params`, `preprocessing.numeric` | `type`: `logistic_regression`, `random_forest`, `mlp`, `hist_gradient_boosting` ou `custom` |
| `model.preprocessing.numeric` | `transform` (`passthrough`, `standard`, `quantile`, `spline`), `impute`, `spline`, `quantile` | |
| `evaluation` | `cv.{enabled,n_splits,n_repeats}`, `recall_floor`, `gates`, `refit_on_all_data` | `gates` aceitos: `min_roc_auc`, `min_average_precision`, `min_precision_at_recall`, `max_ece`, `max_brier` |
| `aws` | `enabled`, `region`, `s3.{bucket,prefix,sse,kms_key_id}`, `sagemaker.{register,role_arn,image_uri,environment,tags}` | valores `"${VARIAVEL}"` vêm do ambiente (variáveis do GitHub) |
| `package` | `extra_files` | arquivos extras dentro do `model.tar.gz` (ex.: script de inferência) |

Chaves desconhecidas são rejeitadas, então um erro de digitação falha na hora.

## 4. Como adicionar mais modelos

**Sem tocar no código:** use `type: custom` com qualquer classificador scikit-learn compatível (precisa de `predict_proba`).

```yaml
model:
  type: custom
  class_path: sklearn.ensemble:ExtraTreesClassifier
  params: {n_estimators: 300, min_samples_leaf: 8}
```

**Registrando um nome novo:** em `models.py`:

```python
@register_model("extra_trees")
def _extra_trees(params, seed):
    return ExtraTreesClassifier(**{"random_state": seed, **params})
```

Para classes próprias (`custom`), o módulo precisa estar instalado também no ambiente de **inferência**, pois o `joblib` grava a referência à classe.

## 5. Pré-requisitos na AWS

1. **Tabela no Glue Catalog** com as colunas do YAML. Os nomes em `data.features` são os da **tabela** (o Athena usa minúsculas com `_`: `tenure_months`, `monthly_charges` ...). Ajuste `database`, `table` e os nomes ao schema real.
2. **Athena:** um *workgroup* e um local de resultados no S3 (`ATHENA_OUTPUT_LOCATION`).
3. **Bucket S3 dos modelos** (`MODEL_BUCKET`). O código grava `s3://<bucket>/<prefix>/<modelo>/<run_id>/model.tar.gz` mais `metrics.json`, `metadata.json` e `config.resolved.yaml`, com criptografia (`AES256` ou KMS).
4. **Papel de execução do SageMaker** (`SAGEMAKER_ROLE_ARN`): lê o bucket do modelo e baixa a imagem do ECR.
5. **Imagem de inferência** (`INFERENCE_IMAGE_URI`). **Atenção à versão do scikit-learn:** o `model.joblib` é um pickle e só carrega com versão compatível. O `metadata.json` registra as versões do treino; use a mesma na imagem de inferência. Fixe as versões em um `requirements` congelado depois da primeira execução.
6. **Papel do GitHub Actions via OIDC** (sem chaves de acesso guardadas no GitHub).

### Política de confiança (OIDC)

```json
{
  "Version": "2012-10-17",
  "Statement": [{
    "Effect": "Allow",
    "Principal": {"Federated": "arn:aws:iam::<CONTA>:oidc-provider/token.actions.githubusercontent.com"},
    "Action": "sts:AssumeRoleWithWebIdentity",
    "Condition": {
      "StringEquals": {"token.actions.githubusercontent.com:aud": "sts.amazonaws.com"},
      "StringLike": {"token.actions.githubusercontent.com:sub": "repo:<ORG>/<REPO>:environment:ml-training"}
    }
  }]
}
```

Como o job declara `environment: ml-training`, o `sub` do token é `repo:<ORG>/<REPO>:environment:ml-training` (e não `ref:refs/heads/main`). Se remover o `environment` do workflow, troque o `sub`.

### Permissões mínimas sugeridas (ajuste recursos e valide no seu ambiente)

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {"Sid": "GlueRead", "Effect": "Allow",
     "Action": ["glue:GetTable", "glue:GetDatabase", "glue:GetPartitions"],
     "Resource": ["arn:aws:glue:<REGIAO>:<CONTA>:catalog", "arn:aws:glue:<REGIAO>:<CONTA>:database/<DATABASE>", "arn:aws:glue:<REGIAO>:<CONTA>:table/<DATABASE>/<TABELA>"]},
    {"Sid": "AthenaQuery", "Effect": "Allow",
     "Action": ["athena:StartQueryExecution", "athena:GetQueryExecution", "athena:GetQueryResults", "athena:GetWorkGroup"],
     "Resource": "arn:aws:athena:<REGIAO>:<CONTA>:workgroup/<WORKGROUP>"},
    {"Sid": "S3DataRead", "Effect": "Allow",
     "Action": ["s3:GetObject", "s3:ListBucket", "s3:GetBucketLocation"],
     "Resource": ["arn:aws:s3:::<BUCKET_DOS_DADOS>", "arn:aws:s3:::<BUCKET_DOS_DADOS>/*"]},
    {"Sid": "S3AthenaResultsAndModels", "Effect": "Allow",
     "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket", "s3:GetBucketLocation", "s3:AbortMultipartUpload"],
     "Resource": ["arn:aws:s3:::<BUCKET_RESULTADOS_ATHENA>", "arn:aws:s3:::<BUCKET_RESULTADOS_ATHENA>/*", "arn:aws:s3:::<BUCKET_DOS_MODELOS>", "arn:aws:s3:::<BUCKET_DOS_MODELOS>/*"]},
    {"Sid": "SageMakerModel", "Effect": "Allow",
     "Action": ["sagemaker:CreateModel", "sagemaker:AddTags"],
     "Resource": "arn:aws:sagemaker:<REGIAO>:<CONTA>:model/churn-telecom-*"},
    {"Sid": "PassRole", "Effect": "Allow", "Action": "iam:PassRole",
     "Resource": "arn:aws:iam::<CONTA>:role/<PAPEL_DE_EXECUCAO_SAGEMAKER>",
     "Condition": {"StringEquals": {"iam:PassedToService": "sagemaker.amazonaws.com"}}}
  ]
}
```

Se a tabela usa **Lake Formation**, conceda também as permissões de dados lá. Se usar KMS, inclua `kms:GenerateDataKey` e `kms:Decrypt` na chave.

## 6. Configuração no GitHub

**Settings → Secrets and variables → Actions → Variables:** `AWS_REGION`, `AWS_ROLE_TO_ASSUME`, `MODEL_BUCKET`, `ATHENA_OUTPUT_LOCATION`, `SAGEMAKER_ROLE_ARN`, `INFERENCE_IMAGE_URI`. **Settings → Environments:** crie `ml-training` (opcionalmente com aprovação manual). Nenhum *secret* é necessário.

**Execução:** Actions → *Treinar e registrar modelo* → *Run workflow* → escolha o YAML (e, se quiser, `dry_run` ou sobrescritas). O workflow roda os testes, assume o papel por OIDC, treina e publica `metrics.json`, `metadata.json` e `config.resolved.yaml` como artefatos, e escreve um resumo na página da execução. As entradas do workflow passam por variáveis de ambiente e por validação do caminho (`configs/*.yaml`), não são interpoladas direto no *shell*.

## 7. Contrato de entrada do modelo treinado

O pipeline treinado espera exatamente as colunas de `data.features` **com os nomes da tabela** (por exemplo `tenure_months`, não `Tenure Months`, como nos notebooks). A API de inferência deve usar esses nomes. `total_charges` ausente ou em branco é tratado pelo próprio pipeline.

## 8. O que foi testado e o que não foi

| Verificado | Como |
|---|---|
| Validação do YAML, fábrica de modelos, leitura/limpeza de dados, métricas, gates, empacotamento, chamadas a S3 e SageMaker (com clientes simulados), fluxo completo, códigos de saída | 40 testes (`unittest`; o `pytest` os executa, mas **não foi rodado aqui**) |
| Reprodução dos notebooks com os dados reais (`--local-data`, `--dry-run`) | LR splines: AUC 0,8537 e AP 0,6734 no teste (notebook: 0,8538 e 0,6739). RF: 0,8565 e 0,6711. MLP: 0,8506 e 0,6717 (idêntico ao notebook) |

| **Não verificado** | Observação |
|---|---|
| Leitura real do Glue/Athena, upload real no S3, `CreateModel` real no SageMaker | só com clientes simulados; teste com `--dry-run` e depois com uma execução real |
| Execução do workflow no GitHub Actions e a política IAM/OIDC acima | revise e valide no seu ambiente |
| Compatibilidade do `model.joblib` com a imagem de inferência | depende das versões; confira o `metadata.json` |
| Compatibilidade de versões do `awswrangler` com o pandas instalado | congele as versões depois do primeiro sucesso |

## 9. Decisões e limites

- Os **quality gates** do YAML (AUC ≥ 0,80, AP ≥ 0,60, ECE ≤ 0,05) são **exemplos** calibrados nos experimentos; ajuste ao seu critério.
- O `metadata.json` guarda o **limiar out-of-fold** para o recall alvo (`operating_point_oof`), útil para a API, mas ele deve ser tratado como estimativa.
- Dados e artefatos não são versionados no Git: `data/` e `artifacts/` devem ficar no `.gitignore`.
