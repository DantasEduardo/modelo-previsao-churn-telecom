# Model Card — Previsão de Churn Telecom

**Versão:** 1.1 · **Data:** 30/11/2026  
**Status:** candidato recomendado na etapa experimental; **não validado para produção**  
**Projeto:** `modelo-previsao-churn-telecom` · **Branch de referência:** `feature/exp-modelo`  
**Artefato:** `notebooks/exp05_resultados_stress/modelo_recomendado.pkl` 
**Registro:** `notebooks/exp05_resultados_stress/decisao.json`  
**Documentos relacionados:** [ML Canvas](ML_CANVAS.md) · [Métricas de Negócio](METRICAS_NEGOCIO.md)


## 1. Visão geral

O candidato recomendado é uma **regressão logística com transformação spline das variáveis numéricas (LR splines)**. A escolha não ocorreu por ter o maior AP: o MLP apresentou o maior AP médio na validação cruzada aninhada, mas LR splines permaneceu dentro da faixa de equivalência prática definida antes da execução e apresentou o menor custo ponderado entre os candidatos elegíveis.

## 2. Uso pretendido

- Apoiar a **priorização** de clientes com maior probabilidade estimada de churn para ações de retenção.
- Apoiar análises de listas de clientes, **com revisão humana**.

**Usos não pretendidos:** decisões automáticas de cancelamento, preço, contrato, cobrança ou restrição de serviço; substituição de análise humana; garantia de churn futuro; aplicação em outras empresas, períodos ou populações sem validação; interpretação da probabilidade como causalidade ou como explicação individual; **estimativa do efeito de uma ação de retenção** (o modelo prevê risco, não efeito).

## 3. Modelo, método e entrada

| Campo | Descrição |
|---|---|
| Família | Regressão logística com splines nas numéricas |
| Implementação | `scikit-learn` (`Pipeline`: pré-processamento + `LogisticRegression`) |
| Saída | probabilidade de churn, `predict_proba(X)[:, 1]`, entre 0 e 1 |
| Métrica da busca | Average Precision (AP) |
| Validação principal | validação cruzada aninhada (50 folds externos) |
| Regra de equivalência | `ROPE_AP = 0,005`; limite de probabilidade de ser pior: 20 % |
| Hiperparâmetros finais | `C = 0,3974`, `degree = 3`, `n_knots = 8` |
| Semente da divisão | 42 |
| Tratamento de ausentes | `Total Charges` ausente é imputado com 0 pelo próprio pipeline (11 casos, todos com `Tenure Months` = 0) |

O pipeline serializado deve ser utilizado **integralmente**, incluindo seu pré-processamento. Não reproduza as transformações manualmente sem conferir o código do experimento.

**Entrada esperada** (19 variáveis; valores categóricos devem estar **exatamente** como abaixo, em inglês, pois o pipeline foi treinado assim):

| Variável | Tipo | Valores aceitos |
|---|---|---|
| `Gender` | categórica | Female, Male |
| `Senior Citizen` | categórica | No, Yes |
| `Partner` | categórica | No, Yes |
| `Dependents` | categórica | No, Yes |
| `Tenure Months` | numérica | 0 a 72 |
| `Phone Service` | categórica | No, Yes |
| `Multiple Lines` | categórica | No, No phone service, Yes |
| `Internet Service` | categórica | DSL, Fiber optic, No |
| `Online Security` | categórica | No, No internet service, Yes |
| `Online Backup` | categórica | No, No internet service, Yes |
| `Device Protection` | categórica | No, No internet service, Yes |
| `Tech Support` | categórica | No, No internet service, Yes |
| `Streaming TV` | categórica | No, No internet service, Yes |
| `Streaming Movies` | categórica | No, No internet service, Yes |
| `Contract` | categórica | Month-to-month, One year, Two year |
| `Paperless Billing` | categórica | No, Yes |
| `Payment Method` | categórica | Bank transfer (automatic), Credit card (automatic), Electronic check, Mailed check |
| `Monthly Charges` | numérica | 18.25 a 118.8 |
| `Total Charges` | numérica | 18.8 a 8685 (11 ausentes) |

## 4. Dados

- **Fonte:** IBM Telco Customer Churn.
- **Tamanho:** 7.043 registros; **alvo** `Churn Value`; prevalência de aproximadamente 26,5 % de churn.
- **Divisão:** 80 % treino (5.634) e 20 % teste (1.409), estratificada, `random_state=42`. O teste foi usado **uma única vez**, depois da decisão.
- **Natureza:** retrato tabular único, **sem dimensão temporal**.
- **Excluídas:** `CustomerID`, `Count`, `Country`, `State` (constante); `Churn Label` (duplica o alvo); `Churn Reason` (só existe para quem já cancelou); `Churn Score` (derivado do desfecho: sozinho tem AUC 0,94); `CLTV` (derivado do desfecho); geografia (não melhorou o modelo). Nenhuma delas entra no modelo.
- **Baseline:** utiliza 23 variáveis, **incluindo geografia**; portanto, a comparação campeão × baseline **não isola somente o efeito do algoritmo**.

## 5. Fatores relevantes e atributos sensíveis

O modelo recebe como entrada **`Gender`, `Senior Citizen` (idade), `Partner` e `Dependents`**. São atributos pessoais ou proxies de características protegidas. Eles aumentam o poder preditivo, mas criam **risco de tratamento desigual** entre grupos (seção 7.4). Não foi testada uma versão sem esses atributos; recomenda-se medir o custo em desempenho de removê-los antes de qualquer uso operacional.

## 6. Métricas

| Papel | Métrica | Por quê |
|---|---|---|
| **Seleção (principal)** | Average Precision (AP) | qualidade do ranking dos churners, sem depender de corte; sensível ao desbalanceamento |
| Secundária | ROC-AUC | ranking global; comparável ao baseline |
| Ponto de operação | Precisão @ recall 80 % (`P@R80`) | traduz o ranking na meta de captura |
| Probabilidades | Brier e ECE | necessárias para regras de custo |
| Negócio | precisão@k, recall@k, lift@k | ver [Métricas de Negócio](METRICAS_NEGOCIO.md) |

Acurácia e F1 a 0,5 **não** foram usadas para selecionar modelos: dependem do corte e, com 26,5 % de churn, "ninguém cancela" já acerta 73,5 %.

## 7. Avaliação

### 7.1 Validação cruzada aninhada

A execução `STRESS` concluiu 50 folds externos (5 folds × 10 repetições). A busca interna ocorreu somente nos dados de treino de cada fold externo.

| Candidato | AP médio | AUC médio |
|---|---:|---:|
| MLP | 0,6894 | 0,8624 |
| LR splines | 0,6876 | 0,8613 |
| Random Forest | 0,6859 | 0,8623 |
| LR baseline | 0,6542 | 0,8488 |

MLP, LR splines e Random Forest **não diferem de forma significativa** entre si; os três superam o baseline com significância (correção de Holm). LR splines foi selecionado pelo menor custo ponderado entre os candidatos elegíveis, **não por superioridade preditiva**.

### 7.2 Confirmação no teste (campeão × baseline)

| Métrica | LR splines (campeão) | LR baseline |
|---|---:|---:|
| ROC-AUC | 0,8538 | 0,8364 |
| Average Precision | 0,6739 | 0,6247 |
| Precisão @ recall 80 % | 0,507 | 0,496 |

Diferença campeão − baseline (bootstrap pareado do teste, registrado no notebook): **Δ AUC = +0,0173 [+0,0079; +0,0264]** e **Δ AP = +0,0482 [+0,0169; +0,0778]**, ambos com intervalo excluindo zero. A diferença em `P@R80` não é significativa. As comparações entre LR splines, MLP e Random Forest no teste não indicaram diferenças significativas; isso **não prova equivalência**: o teste tem 1.409 registros, dos quais 374 são churners, e precisão limitada para diferenças pequenas.

### 7.3 Calibração

| | LR splines | LR baseline |
|---|---:|---:|
| Brier (teste) | 0,1330 | 0,1651 |
| ECE (teste) | 0,0232 | 0,1266 |

O campeão está **calibrado**: probabilidade média prevista de 26,7 % contra 26,5 % de churn real no teste. O baseline está descalibrado, efeito do `class_weight="balanced"`. A calibração permite comparar a probabilidade diretamente a um limiar de custo (ver [Métricas de Negócio](METRICAS_NEGOCIO.md), seção 3.2).

### 7.4 Desempenho por grupo (análise exploratória)

Recalculado a partir do artefato, no conjunto de teste. "Sinalizados" = fração do grupo entre os **30 % de maior risco do teste** (o mesmo limiar para todos os grupos).

| Variável | Grupo | n | Churners | Churn real | Prob. média prevista | Sinalizados (top 30 %) | Recall no top 30 % | AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Gender | Feminino | 687 | 193 | 28,1 % | 26,6 % | 30,3 % | 64,2 % | 0,848 |
| Gender | Masculino | 722 | 181 | 25,1 % | 26,8 % | 29,8 % | 68,5 % | 0,861 |
| Senior Citizen | Não idoso | 1.187 | 276 | 23,3 % | 23,9 % | 25,3 % | 62,3 % | 0,859 |
| Senior Citizen | Idoso | 222 | 98 | 44,1 % | 41,6 % | 55,4 % | 77,6 % | 0,777 |
| Partner | Sem parceiro | 736 | 248 | 33,7 % | 33,4 % | 39,8 % | 70,6 % | 0,821 |
| Partner | Com parceiro | 673 | 126 | 18,7 % | 19,4 % | 19,3 % | 57,9 % | 0,877 |
| Dependents | Sem dependentes | 1.083 | 347 | 32,0 % | 33,0 % | 39,0 % | 71,2 % | 0,830 |
| Dependents | Com dependentes | 326 | 27 | 8,3 % | 5,9 % | 0,3 % | 3,7 % | 0,882 |

**Leitura:**

- **`Gender`: sem diferença relevante.** Taxa de sinalização de 30,3 % (feminino) e 29,8 % (masculino); Δ AUC (feminino − masculino) = −0,013 [−0,054; +0,027], intervalo que inclui zero.
- **`Senior Citizen`: sinalização e desempenho diferentes.** Idosos são sinalizados em 55,4 % dos casos, contra 25,3 % dos não idosos (razão de 2,2×), um pouco acima da razão do churn real (44,1 % contra 23,3 %; razão de 1,9×). Porém, o **ranking é pior dentro do grupo idoso**: AUC 0,777 contra 0,859, Δ (não idoso − idoso) = +0,082 [+0,024; +0,152], intervalo que **exclui zero**.
- **`Dependents`: grupo praticamente nunca sinalizado.** Com dependentes, 0,3 % são sinalizados e o recall no top 30 % é de 3,7 % (apenas 27 churners no grupo). O modelo "aprendeu" que ter dependentes é um forte protetor contra churn (churn real de 8,3 % contra 32,0 %; a probabilidade média prevista é de 5,9 %, abaixo do observado), mas **quase não detecta** os que, ainda assim, cancelam. O ranking **dentro** do grupo é bom (AUC 0,882); o problema é que os scores do grupo ficam todos abaixo do limiar global do top 30 %, o que sugere avaliar limiares por grupo ou uma versão do modelo sem esses atributos.
- **`Partner`: sinalização proporcional ao churn real.** Com parceiro, 19,3 % são sinalizados, contra 39,8 % sem parceiro (churn real de 18,7 % e 33,7 %); o ranking é melhor para quem tem parceiro (AUC 0,877 contra 0,821).

**Limites desta análise:** um único conjunto de teste, grupos pequenos (por exemplo, 98 churners idosos e 27 com dependentes), limiar único arbitrário (top 30 %), sem correção para comparações múltiplas. **Serve para documentar risco e orientar monitoramento, não como auditoria de equidade.**

### 7.5 Capacidade de abordagem (resumo)

No teste, ao abordar os **20 % de maior risco**: precisão de **67,7 %** e captura de **51,1 %** dos churners (lift 2,55); nos **40 %**: precisão de **52,1 %** e captura de **78,6 %**. Tabelas completas, com intervalos de confiança, em [Métricas de Negócio](METRICAS_NEGOCIO.md), seção 4.

## 8. Custo e perfil de recursos

Valores registrados para o candidato recomendado (8 threads lógicas, Windows):

| Medida | Valor |
|---|---:|
| Treino, 1 thread — tempo de relógio | 0,124 s |
| Treino, 1 thread — CPU | 0,109 CPU-s |
| Pico de RAM extra no treino, 1 thread | 4,85 MB |
| RAM do modelo carregado (inclui as bibliotecas importadas; compare entre candidatos, não o valor absoluto) | 67,72 MB |
| Latência p50 / p95 / p99 por linha | 4,88 / 6,81 / 7,31 ms |
| Vazão em lote (1.000 / 100.000 linhas) | 123.800 / 291.800 linhas/s |
| Tamanho serializado | 0,00655 MB |

As medidas são específicas do ambiente e do procedimento de benchmark. A latência inclui entrada como `DataFrame` e pré-processamento; **não representa SLA** e não inclui rede, autenticação, serialização da API, filas ou concorrência de produção.

## 9. Limitações conhecidas

1. **Sem validação temporal:** a divisão é aleatória e estratificada; não demonstra previsão de churn em períodos futuros.
2. **Seleção histórica:** os mesmos registros de treino participaram de experimentos anteriores que influenciaram a escolha das famílias e configurações candidatas. A CV aninhada reduz o viés da busca dentro do procedimento atual, mas não elimina toda a influência das decisões anteriores.
3. **Incerteza estatística:** ausência de diferença significativa no teste não comprova equivalência.
4. **Sensibilidade da decisão:** LR splines foi recomendado em 10 combinações da análise de sensibilidade e MLP em 8; a recomendação depende do ROPE, do limiar de empate e dos pesos de custo.
5. **Custo dependente do ambiente:** tempo, memória e latência variam com hardware, versões, carga e temperatura.
6. **Espaço de busca finito:** não foram esgotadas todas as configurações ou famílias de modelos.
7. **Interpretabilidade:** a pontuação usada no custo é um julgamento do analista, não uma medida objetiva.
8. **Teto de desempenho:** com estas variáveis, modelos de famílias diferentes convergem para AUC ≈ 0,86; melhorias relevantes dependem de **informação nova** (uso do serviço, chamados, reajustes), não de ajuste de algoritmo.
9. **Risco por grupo:** idosos e clientes com dependentes têm comportamento diferente do score (seção 7.4); não houve avaliação de uma versão sem atributos sensíveis.
10. **Cálculo por grupo exploratório** (seção 7.4), com amostras pequenas.

## 10. Riscos, vieses e uso responsável

- O score gera falsos positivos e falsos negativos; a capacidade operacional deve ser considerada ao definir limiares.
- **Não utilizar o score para impor condições comerciais desfavoráveis ou negar serviços.** O uso pretendido é oferecer retenção.
- O modelo usa **idade (`Senior Citizen`), gênero e estrutura familiar**. Avaliar o uso com o Jurídico/Privacidade à luz da **LGPD (Lei nº 13.709/2018)**, inclusive em relação a decisões baseadas em tratamento automatizado. Este documento não é parecer jurídico.
- **Medir taxa de abordagem e resultado por grupo** a cada ciclo; testar uma versão sem `Gender`, `Senior Citizen`, `Partner` e `Dependents` e comparar o custo em desempenho.
- Manter revisão humana, rastreabilidade da versão do modelo e possibilidade de desativação e *rollback*.

## 11. Monitoramento recomendado antes de produção

Definir o horizonte de previsão e o momento de disponibilidade de cada variável; executar validação temporal; avaliar calibração em período recente; monitorar *drift*, taxa de churn, precisão no volume de clientes abordados e estabilidade das variáveis; medir o efeito da ação com **grupo de controle**; definir política de retreino, aprovação, versionamento e *rollback*; executar testes de contrato, integração, carga, latência e falha da API. Detalhes e gatilhos sugeridos em [Métricas de Negócio](METRICAS_NEGOCIO.md), seção 8.

## 12. Reprodutibilidade

| Componente | Versão |
|---|---|
| Python | 3.12.1 |
| scikit-learn | 1.9.1 |
| NumPy | 2.5.4 |
| pandas | 3.1.0 |
| joblib | 1.6.0 |

O notebook também usa SciPy, psutil, threadpoolctl, cloudpickle, seaborn e matplotlib. O `.pkl` deve ser carregado em um ambiente com as **mesmas versões** de scikit-learn, NumPy e pandas. Sementes: 42 (divisão e modelos), 2025 (folds externos), 2026 (etapa A).
