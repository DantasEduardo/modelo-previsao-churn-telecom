# Benchmark da API de Inferência — `benchmark/`

Esta pasta contém um cliente HTTP para executar chamadas sequenciais ou concorrentes contra a API de inferência e registrar latência, vazão, sucesso e falhas. O notebook `avaliacao_benchmark_churn.ipynb` lê os arquivos CSV/JSON produzidos pelo script e aprofunda a análise.

## Estrutura

```text
benchmark/
├── benchmark.py                    # executor de requisições HTTP
├── payload.json                    # payload válido de referência
├── avaliacao_benchmark_churn.ipynb # análise dos relatórios
└── results/                        # CSV e JSON de execuções
```

## Métricas coletadas

- Total de requisições, sucessos, falhas e respectivas taxas.
- Duração total e throughput em requisições por segundo (RPS).
- Latência mínima, máxima, média, mediana e desvio-padrão.
- Percentis p50, p90, p95, p99 e p99.9.
- Status HTTP, tamanho da resposta e descrição de erro por requisição.
- Primeira requisição, registrada separadamente, e chamadas de warm-up.

A latência é medida no cliente com `time.perf_counter_ns()`. Os percentis são calculados sobre requisições bem-sucedidas; falhas continuam contabilizadas nas taxas e no relatório de erros. O throughput considera o total de chamadas no tempo decorrido.

## Instalação

O script requer `requests`. A partir da raiz do projeto:

```bash
python -m pip install requests
```

A API deve estar acessível e o payload deve respeitar o schema de `POST /invocations`. O payload de referência está em `payload.json`.

## Uso

A partir da pasta `benchmark/`:

```bash
python benchmark.py
```

A configuração padrão é:

- URL: `http://localhost:8080/invocations`
- Payload: `payload.json`
- 1.000 requisições medidas
- Concorrência máxima de 5 chamadas
- 5 chamadas de warm-up
- Timeout de 30 segundos por requisição
- Diretório de saída: `results/`

Exemplo explícito:

```bash
python benchmark.py \
  --url http://localhost:8080/invocations \
  --payload payload.json \
  --requests 1000 \
  --concurrency 5 \
  --warmup 5 \
  --timeout 30 \
  --output results
```

Parâmetros disponíveis:

| Parâmetro | Descrição |
|---|---|
| `--url` | URL completa do endpoint. |
| `--payload` | Caminho do JSON enviado em todas as chamadas. |
| `--requests` | Número de chamadas medidas (mínimo 1). |
| `--concurrency` | Número máximo de workers HTTP (mínimo 1). Valor 1 executa sequencialmente. |
| `--warmup` | Número de chamadas de aquecimento (mínimo 0). |
| `--timeout` | Timeout por chamada, em segundos (maior que zero). |
| `--output` | Diretório para os relatórios. |
| `--header` | Header HTTP no formato `Nome:Valor`; pode ser repetido. |
| `--skip-json-validation` | Não exige JSON válido na resposta 2xx. |

## Arquivos de saída

Cada execução cria arquivos com timestamp:

- `benchmark_YYYYMMDD_HHMMSS.csv`: uma linha por requisição medida, com timestamp, latência, status, sucesso/erro e bytes da resposta.
- `benchmark_YYYYMMDD_HHMMSS.json`: configuração, resultado da primeira requisição, métricas agregadas e lista de falhas.

Os resultados existentes em `results/` são exemplos de execuções anteriores; não devem ser tratados como garantia de desempenho em outro hardware, rede, ambiente AWS ou nível de concorrência.

## Análise dos resultados

Abra `avaliacao_benchmark_churn.ipynb` para examinar:

1. latência média, mediana e percentis;
2. throughput e taxa de sucesso;
3. distribuição e evolução da latência;
4. outliers;
5. primeira chamada separada das demais;
6. atendimento a uma meta de latência configurada na análise.

A primeira chamada pode incluir custos de inicialização ou aquecimento e por isso não deve ser automaticamente misturada com a distribuição das chamadas medidas.
