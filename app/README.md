# API de Inferência — `app/`

Este componente disponibiliza o modelo de churn por uma API HTTP construída com **FastAPI**. A organização separa entrada HTTP, entidades/contratos, adaptador do modelo e configuração de logging.

## Responsabilidades e estrutura

```text
app/
├── adapters/
│   └── model_adapter.py      # carrega model.joblib e executa predict/predict_proba
├── domain/
│   └── logging_config.py     # configuração de logs estruturados
├── entities/
│   └── entitie.py            # contrato Pydantic da requisição
├── entrypoint/
│   ├── main.py               # inicialização via Uvicorn
│   └── server.py             # aplicação FastAPI e endpoints
├── tests/                    # testes automatizados
├── Dockerfile
├── requirements.txt
├── requirements-test.txt
└── pytest.ini
```

### Fluxo de inferência

1. A aplicação inicializa e, no `lifespan`, carrega o artefato por `ModelAdapter.load()`.
2. O adaptador procura `MODEL_FILENAME` (padrão `model.joblib`) em `SM_MODEL_DIR` (padrão `/opt/ml/model`).
3. O endpoint valida o JSON com `InferenceRequest`, converte os dados em um DataFrame e chama o pipeline carregado.
4. A resposta contém classe prevista, probabilidade de churn e confiança da predição.
5. O logging registra identificador da requisição, latência, versão do modelo e informações da inferência.

O artefato pode ser um pipeline serializado diretamente ou um dicionário com `model` e metadados em `meta`.

## Endpoints implementados

| Método | Rota | Finalidade |
|---|---|---|
| `GET` | `/ping` | Health check: retorna HTTP 200 quando a aplicação e o modelo estão inicializados; caso contrário, 503. |
| `POST` | `/invocations` | Recebe as features de um cliente e retorna a predição. |

**Diferença em relação ao enunciado:** o PDF do Tech Challenge cita `/health` e `/predict` como rotas esperadas na etapa de API. A implementação atual utiliza `/ping` e `/invocations`, nomes do contrato de container de inferência do SageMaker.

### Contrato de entrada

O `POST /invocations` espera `Content-Type: application/json` e um objeto com os seguintes campos:

| Campo | Tipo/valores |
|---|---|
| `tenure_months` | número maior ou igual a zero |
| `monthly_charges` | número maior ou igual a zero |
| `total_charges` | número maior ou igual a zero |
| `gender` | `Male` ou `Female` |
| `senior_citizen`, `partner`, `dependents`, `phone_service`, `paperless_billing` | `Yes` ou `No` |
| `multiple_lines` | `Yes`, `No` ou `No phone service` |
| `internet_service` | `DSL`, `Fiber optic` ou `No` |
| `online_security`, `online_backup`, `device_protection`, `tech_support`, `streaming_tv`, `streaming_movies` | `Yes`, `No` ou `No internet service` |
| `contract` | `Month-to-month`, `One year` ou `Two year` |
| `payment_method` | `Electronic check`, `Mailed check`, `Bank transfer (automatic)` ou `Credit card (automatic)` |

Campos extras são rejeitados (`extra="forbid"`). Os nomes e valores categóricos são sensíveis ao contrato e devem corresponder aos utilizados no treinamento.

Exemplo de payload completo: consulte [`benchmark/payload.json`](../benchmark/payload.json).

### Resposta

Em caso de sucesso, a resposta é um objeto com:

```json
{
  "prediction": 0,
  "churn_probability": 0.23,
  "prediction_confidence": 0.77
}
```

Os valores acima são apenas ilustrativos. `prediction` representa a classe prevista; `churn_probability` é a probabilidade estimada da classe 1; `prediction_confidence` é o maior valor entre a probabilidade de churn e a de não churn. A confiança não substitui calibração nem representa garantia de acerto.

### Códigos HTTP tratados

- `200`: inferência concluída ou health check saudável.
- `400`: JSON inválido ou codificação UTF-8 inválida.
- `415`: tipo de conteúdo diferente de JSON.
- `422`: payload incompatível com o schema.
- `503`: modelo ainda não disponível/serviço não inicializado.
- `500`: falha não prevista durante a inferência.

## Instalação e execução local

Requer Python 3.12 (conforme o Dockerfile) e o artefato `model.joblib`.

```bash
cd app
python -m venv .venv
# Ative o ambiente virtual
python -m pip install -r requirements.txt
```

Configure o diretório do modelo:

```bash
# Linux/macOS
export SM_MODEL_DIR="/caminho/para/modelo"
uvicorn entrypoint.server:app --host 0.0.0.0 --port 8080
```

```powershell
# Windows PowerShell
$env:SM_MODEL_DIR = "C:\caminho\para\modelo"
uvicorn entrypoint.server:app --host 0.0.0.0 --port 8080
```

Teste o health check:

```bash
curl http://localhost:8080/ping
```

Envie a inferência usando o payload de exemplo:

```bash
curl -X POST http://localhost:8080/invocations \
  -H "Content-Type: application/json" \
  --data @../benchmark/payload.json
```

## Docker

O Dockerfile usa `python:3.12-slim`, instala as dependências de runtime, copia os módulos da aplicação, executa com usuário não-root e expõe a porta 8080. O artefato do modelo não é copiado pelo Dockerfile: deve ser disponibilizado no caminho esperado em runtime.

A partir de `app/`:

```bash
docker build -t telco-churn-inference .
```

Exemplo de execução (ajuste o caminho local do diretório que contém `model.joblib`):

```bash
docker run --rm -p 8080:8080 \
  -e SM_MODEL_DIR=/opt/ml/model \
  -v /caminho/local/modelo:/opt/ml/model:ro \
  telco-churn-inference
```

No Windows, ajuste o caminho do volume conforme o terminal e o Docker Desktop.

## Testes e cobertura

Instale as dependências de teste:

```bash
python -m pip install -r requirements-test.txt
```

Execute os testes:

```bash
pytest
```

Relatório de cobertura no terminal:

```bash
pytest --cov=. --cov-report=term-missing
```

Relatório HTML:

```bash
pytest --cov=. --cov-report=html
```

A configuração `pytest.ini` define `pythonpath = .`, `testpaths = tests` e `addopts = -ra`.

## Configuração do modelo

| Variável | Padrão | Descrição |
|---|---|---|
| `SM_MODEL_DIR` | `/opt/ml/model` | Diretório do artefato. |
| `MODEL_FILENAME` | `model.joblib` | Nome do arquivo serializado. |

O modelo deve disponibilizar `predict()` e `predict_proba()` e possuir a classe `1` em `classes_`, pois ela representa churn. O adaptador usa `classes_` para localizar a probabilidade correta.

## Observações operacionais

- O modelo é carregado uma vez durante o startup; o processo não treina o modelo durante uma requisição.
- O servidor do Dockerfile usa um worker Uvicorn.
- O benchmark mede a API HTTP; seus números incluem custos que não aparecem em uma medição direta do pipeline em memória.
- Antes de produção, ainda são necessários testes de integração/deployment, autenticação/autorização, limites de tráfego, monitoramento, gestão de versões e rollback.
