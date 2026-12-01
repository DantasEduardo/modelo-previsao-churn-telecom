# ML Canvas — Previsão de Churn Telecom

**Versão:** 1.0 · **Data:** 30/11/2026 · **Status:** proposta, a validar com os stakeholders  
**Documentos relacionados:** [Métricas de Negócio](METRICAS_NEGOCIO.md) · [Model Card](MODEL_CARD.md)


## 1. Problema e proposta de valor

| | |
|---|---|
| **Problema de negócio** | A operadora perde clientes em ritmo acelerado. A diretoria precisa **identificar com antecedência quem tem maior risco de cancelar** para concentrar ações de retenção onde elas são mais prováveis de funcionar. |
| **Proposta de valor** | Uma **lista priorizada de clientes por risco de churn**, com probabilidades calibradas, que permite abordar menos clientes capturando a maior parte dos cancelamentos: no teste, os **20 % de maior risco** concentram **51 %** dos churners, com precisão de **68 %** (a base tem 26,5 % de churn). |
| **Escala** | 1.869 dos 7.043 clientes do dataset cancelaram (26,5 %). |

## 2. Stakeholders

| Papel  | Interesse | Como usa o modelo | Decide |
|---|---|---|---|
| **Diretoria** | reduzir a perda de receita recorrente | consome KPIs de resultado (churn evitado, ROI) | investimento e metas |
| **Retenção / CRM** | executar campanhas dentro da capacidade | recebe a lista priorizada por ciclo | quem abordar, com qual oferta |
| **Marketing** | desenhar ofertas e canais | define a ação e seu custo | ofertas e orçamento |
| **Financeiro** | valor do cliente e retorno | informa `V`, `C` e valida o ROI | premissas econômicas |
| **Atendimento** | contato direto com o cliente | usa a lista como apoio, com revisão humana | tom e momento da abordagem |
| **Dados / ML** | qualidade e continuidade do modelo | treina, avalia, monitora e versiona | versão do modelo e limiares técnicos |
| **Engenharia** | operar a API de inferência | publica e mantém o serviço | infraestrutura |
| **Jurídico / Privacidade** | conformidade (LGPD) | revisa atributos pessoais e decisões automatizadas | aprovação de uso |
| **Clientes** (impactados) | ofertas pertinentes, sem tratamento discriminatório | recebem (ou não) a abordagem | aceitam ou recusam |

## 3. Decisão e ação

- **Decisão apoiada:** *quais clientes abordar em cada ciclo e em que ordem.*
- **Ação:** oferta de retenção (contato, benefício, ajuste de plano). **Em aberto:** tipo de oferta, canal e custo por contato.
- **Quem decide:** pessoas, com revisão humana; **o modelo não decide sozinho** (ver usos não pretendidos no [Model Card](MODEL_CARD.md)).
- **Restrição principal:** **capacidade operacional** de abordar clientes por ciclo e **orçamento** das ofertas.

## 4. Tarefa de ML

| | |
|---|---|
| **Tipo** | classificação binária supervisionada, usada para **ranqueamento** |
| **Alvo** | `Churn Value` (1 = cancelou), prevalência de 26,5 % |
| **Saída** | **probabilidade de churn** (0 a 1), calibrada, e a posição do cliente no ranking de risco |
| **Fora do escopo** | prever o **efeito** da ação (modelo de *uplift*), prever **quando** cancelará, explicar a causa individual |

## 5. Fontes de dados e coleta

| | |
|---|---|
| **Fonte** | IBM Telco Customer Churna |
| **Volume** | 7.043 clientes, 33 colunas originais |
| **Tipo** | retrato tabular único (**sem dimensão temporal**): contrato, serviços, cobrança e demografia |
| **Rótulo** | `Churn Value`; `Churn Label` é o mesmo dado em texto |
| **Qualidade** | `Total Charges` ausente em 11 clientes (todos com `Tenure Months` = 0, ou seja, ainda sem cobrança) |
| **Divisão** | 80 % treino (5.634) e 20 % teste (1.409), estratificada, `random_state=42` |
| **Em produção** | as 19 variáveis vem da *tb_telco_customer_churn_spec*|

## 6. Variáveis

**Usadas (19):** demografia (`Gender`, `Senior Citizen`, `Partner`, `Dependents`), relacionamento (`Tenure Months`, `Contract`, `Paperless Billing`, `Payment Method`), produtos (`Phone Service`, `Multiple Lines`, `Internet Service`, `Online Security`, `Online Backup`, `Device Protection`, `Tech Support`, `Streaming TV`, `Streaming Movies`) e cobrança (`Monthly Charges`, `Total Charges`).

**Excluídas, e por quê:**

| Variável | Motivo |
|---|---|
| `CustomerID`, `Count`, `Country`, `State` | identificador ou constante |
| `Churn Label` | duplica o alvo |
| `Churn Reason` | só existe para quem **já cancelou** (informação posterior ao evento) |
| `Churn Score` | pontuação derivada do desfecho: **sozinha tem AUC 0,94**, padrão compatível com uma variável construída com o resultado |
| `CLTV` | derivada após o cancelamento (a EDA a trata com ressalva); não agregou desempenho nos testes |
| Geografia (`City`, `Zip Code`, `Latitude`, `Longitude`) | não melhorou o modelo (ruído, centenas de categorias) |

**Atributos sensíveis presentes como entrada:** `Gender`, `Senior Citizen` (idade), `Partner`, `Dependents`. Ver análise por grupo no [Model Card](MODEL_CARD.md).

## 7. Construção do modelo

| | |
|---|---|
| **Candidatos** | regressão logística (baseline e com splines), Random Forest, MLP (`MLPClassifier`) |
| **Procedimento** | EDA → baseline → RF e MLP → CV repetida → **CV aninhada (50 folds externos)** com busca de hiperparâmetros → decisão por regra pré-registrada → teste único |
| **Campeão** | **LR splines**: empata em ranking com MLP e RF (AP aninhado 0,688 contra 0,689 e 0,686) e tem o **menor custo** (treino ≈ 0,12 s, latência ≈ 6,8 ms, modelo de ≈ 7 KB) |
| **Reprodutibilidade** | sementes fixas; versões registradas em `decisao.json` |

## 8. Avaliação offline

| Tipo | Métrica | Resultado do campeão |
|---|---|---|
| **Técnica (principal)** | Average Precision | 0,6739 no teste (baseline: 0,6247); 0,6876 na CV aninhada |
| Técnica | ROC-AUC | 0,8538 (baseline: 0,8364) |
| Técnica | Calibração (Brier / ECE) | 0,133 / 0,023 (baseline: 0,165 / 0,127) |
| **De negócio** | Valor líquido / ROI por ciclo, precisão@k, recall@k, lift@k | definidos em [Métricas de Negócio](METRICAS_NEGOCIO.md); parâmetros `V`, `s`, `C` **em aberto** |

Por que AP e não acurácia ou F1 a 0,5: com 26,5 % de churn, "ninguém cancela" já acerta 73,5 %; F1 a 0,5 depende do corte, que é decisão de negócio (custo da ação), não de modelagem.

## 9. Previsão e implantação

| | |
|---|---|
| **Modo** | em lote por ciclo de campanha e consulta unitária via API |
| **API (Etapa 3)** | `GET /health` e `POST /predict` (FastAPI), recebendo as 19 variáveis e retornando a probabilidade de churn |
| **Latência medida** | p95 ≈ 6,8 ms por linha |
| **Artefato** | `notebooks/exp05_resultados_stress/modelo_recomendado.pkl`, pipeline completo com pré-processamento |
| **Pré-requisitos de produção** | horizonte de previsão definido, validação temporal, política de retreino e *rollback* |

## 10. Monitoramento

Precisão@k e recall@k realizados, taxa de churn da base, calibração, *drift* das variáveis, taxa de abordagem por grupo, latência e cobertura, com gatilhos sugeridos em [Métricas de Negócio, seção 8](METRICAS_NEGOCIO.md). Efeito real da ação medido com **grupo de controle**.

## 11. Riscos e ética

| Risco | Mitigação |
|---|---|
| **Uso de idade e estrutura familiar** como entradas; clientes idosos são sinalizados com mais frequência e clientes com dependentes quase nunca | monitorar por grupo, avaliar uma versão sem esses atributos, revisão do Jurídico (LGPD) |
| **Uso indevido** do score para preço, contrato ou restrição de serviço | usos não pretendidos formalizados no Model Card |
| **Falsos positivos** (custo da abordagem) e **falsos negativos** (retenção perdida) | limiar por custo (`1/r`) e capacidade |
| **Generalização:** retrato único de um dataset sem validação temporal | validar possibilidade de adicionar janela temporal |
| **Confundir risco com efeito da ação** | grupo de controle e, no futuro, modelo de *uplift* |

## 12. Questões em aberto

1. Horizonte de previsão (30, 60 ou 90 dias) e data de corte das variáveis.
2. Ação de retenção, canal, custo `C`, valor `V` e capacidade por ciclo.
3. Existência de histórico de campanhas para estimar `s`.
4. Aprovação jurídica do uso de `Gender`, `Senior Citizen`, `Partner` e `Dependents`.
