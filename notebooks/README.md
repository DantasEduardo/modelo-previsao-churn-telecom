# Notebooks de Análise e Experimentação — `notebooks/`

Esta pasta concentra o trabalho exploratório e experimental de Machine Learning. Ela atende à separação entre **experimentação em notebooks** e **código produtivo em módulos Python**, conforme as boas práticas do Tech Challenge.

## Sequência recomendada

| Notebook | Escopo |
|---|---|
| `1-analise.ipynb` | Análise Exploratória de Dados (EDA): perfil da base, qualidade, distribuição do churn e associações entre variáveis. O escopo declarado não inclui treino nem pré-processamento para modelagem. |
| `2-baseline.ipynb` | Baseline de classificação com Regressão Logística e ponderação de classes (`class_weight="balanced"`). Referência inicial, sem otimização de hiperparâmetros. |
| `3-exp_random_forest.ipynb` | Experimentos com `RandomForestClassifier`, hipóteses, comparação de configurações e avaliação dos limites informacionais dos dados. |
| `4-exp_mlp.ipynb` | Avaliação de `MLPClassifier`, pré-processamento, regularização, arquitetura, ponderação/reamostragem e comparação com referências. |
| `5-decisao_implantacao.ipynb` | Comparação final de LR splines, MLP e Random Forest, validação cruzada aninhada/repetida, custo de recursos e decisão experimental de implantação. |

## Objetivos da análise

A EDA busca compreender o conjunto de dados e apoiar a definição de métricas e hipóteses. Os notebooks seguintes constroem uma referência simples, investigam modelos mais complexos e comparam resultados sob protocolos documentados.

A prevalência de churn registrada nos experimentos é de aproximadamente 26,5%. Por isso, acurácia isolada pode ser enganosa. As análises consideram principalmente:

- **Average Precision (AP):** qualidade do ranking, especialmente útil em classificação desbalanceada;
- **ROC-AUC:** capacidade global de ordenação;
- **Precisão no recall-alvo (P@R80):** qualidade da priorização quando se busca capturar pelo menos 80% dos churners;
- **Brier e ECE:** calibração das probabilidades;
- **Métricas de negócio:** precisão@k, recall@k e lift@k, documentadas em `docs/METRICAS_NEGOCIO.md`.

O ponto de corte operacional deve ser definido em função da capacidade e do custo das ações de retenção, não confundido com a qualidade do ranking.

## Resultado e interpretação

A documentação experimental e o Model Card registram que MLP, LR splines e Random Forest apresentaram desempenho preditivo próximo na validação cruzada aninhada. A recomendação final documentada é LR splines por critério de custo ponderado entre candidatos elegíveis, e **não por afirmar que obteve a maior métrica preditiva**. O MLP obteve AP médio ligeiramente superior no resumo de validação cruzada descrito no Model Card.

A decisão é específica ao dataset, ao protocolo, às métricas, aos pesos de custo e ao ambiente medido. Ausência de diferença estatística significativa não prova equivalência entre modelos.

## Instalação e execução

A partir da raiz:

```bash
python -m venv .venv
# Ative o ambiente virtual
python -m pip install -r notebooks/requirements.txt
jupyter lab
```

Abra os notebooks na ordem da tabela. Alguns experimentos podem ser computacionalmente mais caros; leia as células de configuração antes de executar buscas, repetições ou validações extensas.

## Reprodutibilidade

- Verifique as versões das bibliotecas instaladas e os seeds definidos em cada notebook.
- Execute as células na ordem e registre as configurações utilizadas.
- Não misture resultados de execuções com diferentes features, splits, seeds ou versões de bibliotecas sem explicitar a diferença.
- Diferencie resultados reproduzidos ao executar o notebook de resultados históricos já registrados em células Markdown.
- Preserve o conjunto de teste reservado conforme o protocolo de cada experimento; não use o teste para ajustar repetidamente hiperparâmetros.

O notebook de decisão discute limitações do protocolo, incluindo influência de experimentos anteriores na escolha de candidatas e o fato de folds repetidos não serem independentes.

## Relação com `training_model/`

Os notebooks documentam investigação e decisão experimental. `training_model/` implementa uma rotina de treino parametrizada por YAML, com leitura de dados local ou Glue, divisão treino/teste, validação cruzada, métricas, quality gates e integração opcional com S3/SageMaker.

O código de treino automatizado não é uma execução automática dos notebooks e não reproduz necessariamente todos os experimentos históricos. Para executar uma configuração controlada, consulte [`training_model/README.md`](../training_model/README.md).

## Documentos relacionados

- [`docs/ML_CANVAS.md`](../docs/ML_CANVAS.md)
- [`docs/METRICAS_NEGOCIO.md`](../docs/METRICAS_NEGOCIO.md)
- [`docs/MODEL_CARD.md`](../docs/MODEL_CARD.md)
