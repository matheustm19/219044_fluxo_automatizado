# Relatório de desempenho preditivo

**Conjunto de dados:** UCS Oil and Gas Well  
**Alvo:** UCS (Mpa)  
**Data de geração:** 27/11/2026 14:28 UTC  
**Arquivo de resultados analisado:** `results.json`

> **Resumo executivo.** A avaliação comparou quatro modelos de regressão em validação cruzada 5-fold repetida com cinco sementes, para 25 avaliações pareadas por modelo. O índice composto é relativo ao conjunto de modelos analisado; as conclusões inferenciais devem considerar a dependência inerente à validação cruzada.

## 1. Dados e protocolo experimental

Foram analisadas **195 observações**, com **5 atributos preditores** e o alvo **UCS (Mpa)**. As sementes foram `42, 123, 2024, 31415, 271828` e cada repetição utilizou 5 folds com embaralhamento. O arquivo JSON contém as previsões e os valores observados por fold; as predições são out-of-fold.

A avaliação reutiliza as divisões armazenadas no JSON. O script original combinou as partições retornadas por `read_data.py` antes da validação cruzada para incluir todas as observações; padronização foi ajustada dentro de cada fold por pipelines, evitando vazamento da escala entre treino e validação.

### Modelos avaliados

| Modelo | Configuração registrada |
|---|---|
| Regressão linear | StandardScaler + LinearRegression |
| KNN | StandardScaler + KNeighborsRegressor(n_neighbors=5, weights=distance, p=2) |
| SVR (RBF) | StandardScaler + SVR(kernel=rbf, C=10, epsilon=0.1, gamma=scale); SVR is used because UCS is continuous |
| Random Forest | RandomForestRegressor(n_estimators=300, max_features=1.0, min_samples_leaf=1, n_jobs=-1); random_state is the run seed |

**Nota terminológica:** como UCS é uma variável contínua, o modelo de margem utilizado é **SVR** (Support Vector Regression), variante de regressão do SVC; um classificador SVC não seria apropriado sem discretizar o alvo.

## 2. Desempenho preditivo

Valores apresentados como **média ± desvio-padrão entre folds** (25 valores por modelo). R² é adimensional; RMSE está na unidade do alvo (MPa para UCS); MAPE é apresentado em porcentagem. Valores menores de RMSE/MAPE e maiores de R² são preferíveis.

| Modelo | R² (média ± DP) | RMSE (média ± DP) | MAPE (média ± DP) |
|---|---:|---:|---:|
| Regressão linear | 0.7347 ± 0.0670 | 1.7954 ± 0.1845 | 5.1982 ± 0.5866 |
| KNN | 0.7215 ± 0.0635 | 1.8440 ± 0.1906 | 5.2313 ± 0.6524 |
| SVR (RBF) | 0.7584 ± 0.0604 | 1.7078 ± 0.1564 | 4.8073 ± 0.4979 |
| Random Forest | 0.7378 ± 0.0683 | 1.7822 ± 0.2073 | 5.0684 ± 0.6176 |

### Sensibilidade entre sementes

Médias dos cinco folds dentro de cada semente. Essa decomposição ajuda a inspecionar a variabilidade entre repetições; não representa cinco conjuntos de teste independentes.

| Modelo | Semente | R² médio | RMSE médio | MAPE médio (%) |
|---|---:|---:|---:|---:|
| Regressão linear | 42 | 0.7218 | 1.8326 | 5.3028 |
| Regressão linear | 123 | 0.7385 | 1.7756 | 5.1398 |
| Regressão linear | 2024 | 0.7340 | 1.7862 | 5.1575 |
| Regressão linear | 31415 | 0.7454 | 1.7974 | 5.1937 |
| Regressão linear | 271828 | 0.7340 | 1.7855 | 5.1974 |
| KNN | 42 | 0.6854 | 1.9384 | 5.5388 |
| KNN | 123 | 0.7360 | 1.7947 | 5.0756 |
| KNN | 2024 | 0.7362 | 1.8000 | 5.0700 |
| KNN | 31415 | 0.7382 | 1.8176 | 5.1736 |
| KNN | 271828 | 0.7117 | 1.8691 | 5.2987 |
| SVR (RBF) | 42 | 0.7349 | 1.7529 | 4.9218 |
| SVR (RBF) | 123 | 0.7638 | 1.6866 | 4.7593 |
| SVR (RBF) | 2024 | 0.7698 | 1.6594 | 4.6831 |
| SVR (RBF) | 31415 | 0.7642 | 1.7283 | 4.8684 |
| SVR (RBF) | 271828 | 0.7596 | 1.7118 | 4.8038 |
| Random Forest | 42 | 0.7181 | 1.8384 | 5.1675 |
| Random Forest | 123 | 0.7215 | 1.8227 | 5.2506 |
| Random Forest | 2024 | 0.7497 | 1.7425 | 4.9586 |
| Random Forest | 31415 | 0.7645 | 1.7266 | 4.9668 |
| Random Forest | 271828 | 0.7351 | 1.7807 | 4.9985 |

### Figuras

![Distribuição das métricas por modelo](figures/distribuicao_metricas.png)

**Figura 1.** Distribuições por fold das métricas de desempenho. O losango representa a média.

![Valores observados versus previstos](figures/observado_vs_previsto.png)

**Figura 2.** UCS observada versus prevista, agregando as predições out-of-fold das cinco sementes. A linha tracejada indica concordância ideal.

## 3. Comparações estatísticas

### Procedimento

As comparações pareadas utilizaram os mesmos 25 folds para todos os modelos. Para cada par, foi aplicado o **teste t corrigido para validação cruzada repetida de Nadeau–Bengio**, com correção da variância pela razão entre tamanhos de validação e treino e graus de liberdade *N*−1. Os testes foram bicaudais. Os valores de *p* foram ajustados pelo método **Holm–Bonferroni separadamente dentro de cada métrica** (seis comparações por métrica). Na diferença reportada, valores positivos favorecem o primeiro modelo: para RMSE e MAPE a direção foi invertida para representar utilidade.

O teste global de Friedman é apresentado como **exploratório**, pois folds repetidos compartilham observações e não são independentes. Portanto, seus valores de *p* não devem ser interpretados como se houvesse 25 amostras independentes. O teste t corrigido reduz, mas não elimina, as limitações inferenciais da validação cruzada repetida.

### R²

Friedman exploratório: χ² = 15.816, *p* = 0,001.

| Comparação (A vs. B) | Diferença média de utilidade (A−B) | *t* corrigido | gl | *p* bruto | *p* Holm | Conclusão (α = 0,05) |
|---|---:|---:|---:|---:|---:|---|
| Regressão linear vs. KNN | 0.0133 | 0.450 | 24 | 0,657 | 1,000 | Sem evidência de diferença significativa |
| Regressão linear vs. SVR (RBF) | -0.0237 | -1.009 | 24 | 0,323 | 1,000 | Sem evidência de diferença significativa |
| Regressão linear vs. Random Forest | -0.0031 | -0.115 | 24 | 0,910 | 1,000 | Sem evidência de diferença significativa |
| KNN vs. SVR (RBF) | -0.0370 | -1.801 | 24 | 0,084 | 0,506 | Sem evidência de diferença significativa |
| KNN vs. Random Forest | -0.0163 | -0.687 | 24 | 0,499 | 1,000 | Sem evidência de diferença significativa |
| SVR (RBF) vs. Random Forest | 0.0206 | 0.937 | 24 | 0,358 | 1,000 | Sem evidência de diferença significativa |

### RMSE

Friedman exploratório: χ² = 15.816, *p* = 0,001.

| Comparação (A vs. B) | Diferença média de utilidade (A−B) | *t* corrigido | gl | *p* bruto | *p* Holm | Conclusão (α = 0,05) |
|---|---:|---:|---:|---:|---:|---|
| Regressão linear vs. KNN | 0.0485 | 0.526 | 24 | 0,604 | 1,000 | Sem evidência de diferença significativa |
| Regressão linear vs. SVR (RBF) | -0.0876 | -1.097 | 24 | 0,284 | 1,000 | Sem evidência de diferença significativa |
| Regressão linear vs. Random Forest | -0.0133 | -0.148 | 24 | 0,884 | 1,000 | Sem evidência de diferença significativa |
| KNN vs. SVR (RBF) | -0.1362 | -1.726 | 24 | 0,097 | 0,583 | Sem evidência de diferença significativa |
| KNN vs. Random Forest | -0.0618 | -0.759 | 24 | 0,455 | 1,000 | Sem evidência de diferença significativa |
| SVR (RBF) vs. Random Forest | 0.0744 | 0.890 | 24 | 0,382 | 1,000 | Sem evidência de diferença significativa |

### MAPE

Friedman exploratório: χ² = 19.704, *p* = < 0,001.

| Comparação (A vs. B) | Diferença média de utilidade (A−B) | *t* corrigido | gl | *p* bruto | *p* Holm | Conclusão (α = 0,05) |
|---|---:|---:|---:|---:|---:|---|
| Regressão linear vs. KNN | 0.0331 | 0.122 | 24 | 0,904 | 1,000 | Sem evidência de diferença significativa |
| Regressão linear vs. SVR (RBF) | -0.3910 | -1.529 | 24 | 0,139 | 0,697 | Sem evidência de diferença significativa |
| Regressão linear vs. Random Forest | -0.1298 | -0.431 | 24 | 0,671 | 1,000 | Sem evidência de diferença significativa |
| KNN vs. SVR (RBF) | -0.4241 | -1.774 | 24 | 0,089 | 0,533 | Sem evidência de diferença significativa |
| KNN vs. Random Forest | -0.1629 | -0.604 | 24 | 0,551 | 1,000 | Sem evidência de diferença significativa |
| SVR (RBF) vs. Random Forest | 0.2611 | 1.169 | 24 | 0,254 | 1,000 | Sem evidência de diferença significativa |

## 4. Índice composto de desempenho

Para resumir as três métricas em uma medida descritiva única, foi calculado um **Índice Composto Relativo (ICR; 0–100)**. Primeiro, as médias dos folds de cada métrica foram normalizadas por min–max entre os quatro modelos; R² foi orientado para que maior fosse melhor e RMSE/MAPE para que menor fosse melhor. O ICR é a média aritmética dos três componentes, com pesos iguais.

| Modelo | Componente R² | Componente RMSE | Componente MAPE | ICR (0–100) |
|---|---:|---:|---:|---:|
| SVR (RBF) | 100.0 | 100.0 | 100.0 | **100.0** |
| Random Forest | 44.2 | 45.4 | 38.4 | **42.7** |
| Regressão linear | 35.9 | 35.6 | 7.8 | **26.4** |
| KNN | 0.0 | 0.0 | 0.0 | **0.0** |

![Índice composto](figures/indice_composto.png)

**Figura 3.** Índice composto relativo e média de desempenho normalizado. Pontuações dependem dos modelos incluídos e não devem ser comparadas diretamente entre estudos ou conjuntos de candidatos diferentes. O ICR não substitui a análise das métricas individuais nem os testes estatísticos.

## 5. Interpretação e limitações

No conjunto de candidatos avaliado, **SVR (RBF)** obteve o maior ICR. A interpretação do melhor modelo deve permanecer conjunta: R² descreve variância explicada, enquanto RMSE e MAPE refletem escalas e aspectos distintos do erro. Consulte a tabela de métricas e os testes pareados antes de concluir superioridade.

1. O ICR é dependente do conjunto de modelos e dos pesos iguais escolhidos; trata-se de uma síntese descritiva, não de um critério inferencial.
2. A validação cruzada repetida não equivale a validação externa independente. Folds sobrepostos e reutilização das observações introduzem dependência entre resultados.
3. Os hiperparâmetros registrados foram usados sem busca/tuning aninhado. Comparações após seleção de hiperparâmetros exigiriam validação aninhada para estimar generalização sem viés de seleção.
4. O MAPE é interpretável para alvos não nulos; qualquer observação com alvo zero foi excluída do denominador e contabilizada por fold no JSON.
5. As conclusões se limitam ao conjunto de dados, às configurações e ao protocolo registrados no arquivo de resultados.

## 6. Reprodutibilidade

Entrada: `results.json`. O arquivo de entrada preserva configurações, sementes, métricas e previsões por fold. Gerador: `generate_report.py`. Para reproduzir: `python generate_report.py --input results.json --output relatorio_desempenho.md`.

Referência associada ao conjunto de dados: https://www.sciencedirect.com/science/article/pii/S1875510021000238

---

*Relatório gerado automaticamente para análise e preparação de manuscrito. Recomenda-se revisar a adequação do protocolo estatístico e a referência primária dos dados antes da submissão a periódico.*
