# Métricas de Negócio — Previsão de Churn Telecom

**Versão:** 1.0 · **Data:** 30/11/2026 · **Status:** proposta para validação com o negócio  
**Documentos relacionados:** [ML Canvas](ML_CANVAS.md) · [Model Card](MODEL_CARD.md)

> **Aviso importante.** O dataset **não contém** custo de ação, valor do cliente retido nem taxa de sucesso de uma campanha. Este documento, portanto, **define as métricas, as fórmulas e o procedimento de decisão**, e traduz o desempenho **medido** do modelo em capacidade de abordagem. Os parâmetros econômicos (`V`, `s`, `C`, `F`) estão marcados como **a preencher pelo negócio**; nenhum valor monetário foi inventado. Quando aparece um valor de `r`, ele é um **cenário** para leitura da tabela, não uma estimativa.

## 1. Como o modelo gera valor

```
score de risco  →  lista priorizada  →  ação de retenção  →  churn evitado  →  receita retida
   (modelo)         (capacidade)         (marketing/CRM)      (efeito da ação)     (negócio)
```

O valor **não vem da previsão em si, mas da ação que ela permite**. Dois fatos moldam as métricas:

1. O modelo estima o **risco de cancelar**, não o **efeito da ação**. Um cliente de alto risco pode sair de qualquer forma (a ação "não funciona") ou ficar mesmo sem a ação. O efeito real só se mede com **grupo de controle** (seção 7).
2. Há **capacidade operacional finita**: o time de retenção aborda um número limitado de clientes por ciclo. Por isso as tabelas são organizadas por **faixa de maior risco (top-k %)**.

**Escala do problema no dataset** (descritivo): 1.869 dos 7.043 clientes cancelaram (26,5 %). Os que cancelaram pagavam em média **74,44** por mês, contra **61,27** dos que ficaram somados, **139.131** por mês em receita recorrente. A variável `CLTV` do dataset é derivada de origem incerta (a EDA a trata com ressalva) e **não deve ser usada como valor real do cliente** sem confirmar como foi calculada.

## 2. Hierarquia de métricas

| Nível | Métrica | Definição | Quem usa |
|---|---|---|---|
| **Resultado** | Churn evitado | (taxa de churn do grupo de controle − taxa de churn do grupo tratado) × clientes tratados | Diretoria, Retenção |
| **Resultado** | Receita retida | churn evitado × valor `V` de um cliente retido | Diretoria, Financeiro |
| **Resultado** | **Valor líquido** e **ROI** da campanha | `L = n·p·s·V − n·C − F` e `ROI = L / (n·C + F)` | Diretoria, Financeiro |
| **Eficiência** | Custo por cliente retido | `(n·C + F) / (churn evitado)` | Retenção, Financeiro |
| **Eficiência** | Taxa de aceitação da oferta | clientes que aceitaram ÷ clientes abordados | Marketing, CRM |
| **Ponte modelo → negócio** | **Precisão@k** | churners entre os `k %` abordados ÷ clientes abordados | Retenção, Dados |
| **Ponte modelo → negócio** | **Recall@k (captura)** | churners entre os `k %` abordados ÷ todos os churners | Retenção, Dados |
| **Ponte modelo → negócio** | **Lift@k** | precisão@k ÷ taxa de churn da base | Dados |
| **Qualidade do modelo** | AP, AUC, Brier, ECE | ver o [Model Card](MODEL_CARD.md) | Dados |
| **Saúde operacional** | Cobertura, latência, *drift* | seção 8 | Dados, Engenharia |

**Métrica técnica principal:** Average Precision (AP). **Métrica de negócio principal:** valor líquido `L` (ou ROI) por ciclo de campanha, medido contra grupo de controle.

## 3. Modelo econômico

### 3.1 Parâmetros (a preencher pelo negócio)

| Símbolo | Significado | Como estimar | Status |
|---|---|---|---|
| `V` | valor de um cliente **retido** | margem mensal × meses adicionais esperados de permanência (descontados). `Monthly Charges` informa a receita mensal; a **margem** deve vir do Financeiro | **a preencher** |
| `s` | taxa de sucesso da ação: fração dos clientes que **cancelariam** e **ficam** por causa da ação | **teste A/B com grupo de controle** (seção 7); nunca assumir | **a preencher** |
| `C` | custo médio **por cliente abordado** (contato + incentivo esperado) | Marketing/CRM | **a preencher** |
| `F` | custos fixos do ciclo (ferramentas, equipe dedicada) | Marketing/CRM | **a preencher** |
| `n` | clientes abordados (capacidade ou resultado do limiar) | operação | definido pelo ponto de operação |
| `p` | precisão da lista abordada (fração que realmente cancelaria) | medida do modelo (seção 4) | medido |
| `r = s·V / C` | razão benefício/custo por churner abordado | derivada | derivada |

### 3.2 Fórmulas

- **Valor líquido do ciclo:** `L = n · p · s · V − n · C − F`
- **Ponto de equilíbrio de precisão:** `p* = C / (s · V) = 1 / r`. A campanha só dá lucro (ignorando `F`) se a precisão da lista for **maior que `1/r`**.
- **Regra por cliente:** abordar o cliente `i` se `p_i · s · V > C`, isto é, `p_i > 1/r`. Como as probabilidades do modelo estão **calibradas** (ECE de 0,023 no teste), `p_i` pode ser comparado diretamente a `1/r`, sem ajuste.
- **Custo dos erros:** um **falso positivo** custa `C` (abordagem gasta com quem não sairia); um **falso negativo** custa `s·V` (retenção que se deixou de tentar). O limiar ótimo por custo é `1/r`, não 0,5.
- **Ignorando `F`, o valor líquido por cliente abordado, em unidades de `C`, é `p·r − 1`**, usado nas tabelas da seção 5.

> **Limitações do modelo econômico.** Supõe `s` constante entre clientes (na prática varia, e modelos de *uplift* tratam disso); ignora efeitos de canibalização, fadiga de contato e concessões a clientes que ficariam de qualquer forma; trata `V` como único para todos. É uma aproximação de **primeira ordem** para decidir o tamanho da lista, não um modelo financeiro completo.

## 4. Desempenho medido do modelo, traduzido em capacidade de abordagem

**Fonte:** conjunto de teste (**1.409 clientes, 374 churners**), campeão **LR splines**, recalculado a partir de `modelo_recomendado.pkl`. Intervalos de confiança de 95 % por bootstrap do teste. **A amostra é pequena: use as faixas, não os valores pontuais.** Para outra base, multiplique proporcionalmente.

### 4.1 Por faixa de maior risco (uso com capacidade fixa)

| Faixa de maior risco | Clientes no teste | Churners captados | Falsos positivos | Precisão (IC 95 %) | Recall (IC 95 %) | Lift |
|---|---:|---:|---:|---|---|---:|
| Top 5 % | 70 | 61 | 9 | 87,1 % [77,1; 94,3] | 16,3 % [14,2; 18,0] | 3,28 |
| Top 10 % | 141 | 108 | 33 | 76,6 % [69,5; 84,4] | 28,9 % [26,2; 31,9] | 2,89 |
| Top 15 % | 211 | 152 | 59 | 72,0 % [66,4; 78,2] | 40,6 % [37,2; 44,4] | 2,71 |
| Top 20 % | 282 | 191 | 91 | 67,7 % [62,8; 73,4] | 51,1 % [47,3; 55,2] | 2,55 |
| Top 25 % | 352 | 224 | 128 | 63,6 % [58,2; 69,0] | 59,9 % [56,2; 64,1] | 2,40 |
| Top 30 % | 423 | 248 | 175 | 58,6 % [53,9; 64,3] | 66,3 % [62,6; 70,7] | 2,21 |
| Top 40 % | 564 | 294 | 270 | 52,1 % [47,5; 56,7] | 78,6 % [74,8; 82,1] | 1,96 |
| Top 50 % | 704 | 329 | 375 | 46,7 % [42,9; 50,7] | 88,0 % [84,6; 91,4] | 1,76 |

Leitura: ao abordar os **20 % de maior risco**, cerca de **68 %** dos abordados cancelariam e a lista captura **51 %** de todos os churners; com **40 %**, a captura sobe para **79 %**, com precisão de **52 %**. Quanto maior a lista, maior a captura e menor a precisão.

### 4.2 Por limiar de probabilidade (uso com regra de custo)

| Limiar de probabilidade | Clientes sinalizados | Churners captados | Falsos positivos | Precisão | Recall |
|---:|---:|---:|---:|---:|---:|
| ≥ 0,2 | 652 (46 %) | 317 | 335 | 48,6 % | 84,8 % |
| ≥ 0,3 | 540 (38 %) | 290 | 250 | 53,7 % | 77,5 % |
| ≥ 0,4 | 422 (30 %) | 248 | 174 | 58,8 % | 66,3 % |
| ≥ 0,5 | 321 (23 %) | 211 | 110 | 65,7 % | 56,4 % |
| ≥ 0,6 | 219 (16 %) | 156 | 63 | 71,2 % | 41,7 % |

Para qualquer `r`, o limiar de decisão é `1/r` (seção 3.2); esta tabela mostra o que ele implica em tamanho de lista, precisão e captura.

## 5. Regra de bolso: quando a campanha compensa

Em unidades de `C` (custo por cliente abordado), o **valor líquido por cliente abordado** é `p·r − 1`. Se `r` for desconhecido, a coluna "razão mínima" diz o **mínimo de `r`** para a faixa deixar de dar prejuízo. **Os valores de `r` na tabela (2, 3, 5, 10) são cenários de leitura, não estimativas.**

| Faixa | Precisão observada | Razão `r` mínima para compensar (1/precisão) | Valor líquido por cliente abordado, r = 2 | Valor líquido por cliente abordado, r = 3 | Valor líquido por cliente abordado, r = 5 | Valor líquido por cliente abordado, r = 10 |
|---|---:|---:|---:|---:|---:|---:|
| Top 5 % | 87,1 % | 1,15 | +0,74 | +1,61 | +3,36 | +7,71 |
| Top 10 % | 76,6 % | 1,31 | +0,53 | +1,30 | +2,83 | +6,66 |
| Top 20 % | 67,7 % | 1,48 | +0,35 | +1,03 | +2,39 | +5,77 |
| Top 30 % | 58,6 % | 1,71 | +0,17 | +0,76 | +1,93 | +4,86 |
| Top 40 % | 52,1 % | 1,92 | +0,04 | +0,56 | +1,61 | +4,21 |
| Top 50 % | 46,7 % | 2,14 | -0,07 | +0,40 | +1,34 | +3,67 |

**Valor líquido total por 1.000 clientes da base** (em unidades de `C`, sem custos fixos), `n·(p·r − 1)`:

| Faixa | Clientes abordados por 1.000 da base | r = 2 | r = 3 | r = 5 | r = 10 |
|---|---:|---:|---:|---:|---:|
| Top 5 % | 50 | +37 | +81 | +168 | +386 |
| Top 10 % | 100 | +53 | +130 | +283 | +666 |
| Top 20 % | 200 | +71 | +206 | +477 | +1.155 |
| Top 30 % | 300 | +52 | +228 | +579 | +1.459 |
| Top 40 % | 400 | +17 | +226 | +643 | +1.685 |
| Top 50 % | 500 | -33 | +201 | +668 | +1.837 |

**Como usar (exemplo de procedimento com `r` hipotético):** se o negócio estimar `r = 3`, o limiar de probabilidade é `1/3 ≈ 0,33`. Pela tabela 4.2, isso fica entre os limiares 0,3 e 0,4, ou seja, abordar cerca de **30 % a 38 %** da base, com precisão de **59 % a 54 %** e captura de **66 % a 78 %** dos churners. Na tabela acima, com `r = 3` o valor líquido total por 1.000 clientes é máximo em torno de **30 % a 40 %** da base (+228 e +226 em unidades de `C`) e cai nas faixas menores e na de 50 %, o que é coerente com o limiar `1/3`: o ótimo ocorre onde a precisão do **último** cliente adicionado se iguala a `1/r`. Esse é um exemplo de **leitura**, não uma recomendação.

## 6. Procedimento para escolher o ponto de operação

1. **Estimar `r`** com o negócio: `V` (Financeiro), `C` (Marketing/CRM) e `s` (de um piloto; até lá, usar uma faixa conservadora e reportar a sensibilidade).
2. **Definir o limiar** `1/r` (regra de custo) **ou** o `k %` (capacidade operacional), o que for mais restritivo.
3. **Consultar as tabelas 4.1/4.2** para ver precisão e captura esperadas e a faixa de incerteza.
4. **Rodar um piloto** com grupo de controle (seção 7) e **recalcular `s`**; ajustar o limiar.
5. **Registrar** `r`, o limiar, `k` e a versão do modelo em cada ciclo, para auditoria.

## 7. Medição do efeito: grupo de controle

Como o modelo prevê **risco** e não **efeito**, o resultado de negócio só é mensurável com **experimento**:

- Sorteie, **dentro da lista sinalizada**, um grupo de **controle** (sem ação) e um grupo **tratado** (com ação). Defina o tamanho do controle **antes**, por cálculo de poder estatístico para o efeito mínimo de interesse.
- `s = (churn_controle − churn_tratado) / churn_controle` (entre os sinalizados), com intervalo de confiança.
- Compare também uma amostra de **clientes de baixo risco** sem ação, para checar que o score continua separando churners de não churners no período corrente.
- Se `s` estimado ficar abaixo do necessário (`p·s·V < C`), a campanha **não compensa** naquele limiar, mesmo que a precisão seja alta.

## 8. KPIs de monitoramento e gatilhos (valores iniciais **sugeridos**, a calibrar com dados reais)

| KPI | Frequência | Gatilho sugerido |
|---|---|---|
| Precisão@k realizada | por ciclo | abaixo do ponto de equilíbrio `1/r` em 2 ciclos seguidos |
| Recall@k realizado | por ciclo | queda sustentada versus o intervalo da seção 4 |
| Taxa de churn observada da base | mensal | variação de mais de 5 p.p. em relação aos 26,5 % do treino |
| Calibração (previsto × observado) | mensal | ECE acima de 0,05 (no teste: 0,023) |
| *Drift* das variáveis (por exemplo, PSI) | mensal | PSI acima de 0,2 em qualquer variável de entrada (convenção usual) |
| Taxa de abordagem por grupo (por exemplo, idosos) | por ciclo | diferença não explicada por churn real (ver Model Card, seção 7.4) |
| Latência p95 da API | contínua | acima do SLA definido (medido localmente: ≈ 6,8 ms por linha, sem rede) |
| Cobertura (clientes pontuados ÷ base elegível) | por ciclo | abaixo de 99 % |

## 9. Equidade na ação

A [análise por grupo do Model Card](MODEL_CARD.md) mostra que clientes **idosos** são sinalizados com muito mais frequência e que clientes **com dependentes** quase nunca são sinalizados. Por isso:

- **meça a taxa de abordagem e o resultado por grupo** a cada ciclo;
- **não use o score para impor condições desfavoráveis** (preço, contrato, restrição de serviço); o uso pretendido é **ofertas de retenção**;
- **revise com o Jurídico** o uso de idade e de estrutura familiar (LGPD, Lei nº 13.709/2018).

## 10. Premissas e perguntas em aberto para o negócio

1. **Horizonte de previsão:** o modelo foi treinado com um retrato único, sem data de corte. "Churn em quantos dias?" (30, 60, 90) precisa ser definido para reconstruir o rótulo.
2. **Ação:** qual oferta, por qual canal, e qual o custo `C` de cada uma?
3. **Valor `V`:** margem por cliente e permanência adicional esperada após retenção?
4. **Capacidade:** quantos clientes por ciclo a operação consegue abordar?
5. **Sucesso `s`:** existe histórico de campanhas de retenção para estimar um valor inicial?
6. **Meta:** qual redução de churn ou ROI mínimo justifica a continuidade?
