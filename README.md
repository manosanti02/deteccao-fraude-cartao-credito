# Detecção de Fraude em Cartão de Crédito

Projeto de Machine Learning desenvolvido em Python para detectar transações fraudulentas em um cenário de **dados altamente desbalanceados** (onde apenas ~0,17% das transações são fraude).

## 1. O Problema e por que a acurácia engana
A base de dados possui **284.807 transações** (sendo 99,83% normais e apenas 0,17% fraudes). Em cenários assim, um modelo que apenas responde "não é fraude" para tudo teria mais de 99,8% de acurácia, mas não serviria para nada. Por isso, a avaliação focou na **classe de fraude (`Class = 1`)** usando:
- **Recall (Sensibilidade):** quantas fraudes reais o modelo conseguiu encontrar.
- **Precisão (Precision):** das transações marcadas como fraude, quantas eram realmente fraude.
- **F1-score:** equilíbrio entre precisão e recall.
- **Curva Precisão-Recall (AP):** mais informativa que a curva ROC em bases desbalanceadas.

## 2. Preparação dos Dados
- Os dados são lidos diretamente pelo link oficial da base (`pd.read_csv`), sem armazenar o CSV no repositório (pois ultrapassa o limite de 100 MB do GitHub).
- Criação da variável `log_Amount` aplicando `np.log1p(Amount)` para suavizar valores muito extremos, removendo `Amount` e `Time` originais.
- Padronização com `StandardScaler` dentro de um `Pipeline` (evitando vazamento de dados).
- Divisão treino/teste (80/20) com `stratify=y` para preservar a proporção de fraudes.

## 3. Comparação entre os Modelos (Classe Fraude)

| Modelo | Precision | Recall | F1-score | AUC (ROC) | AP (PR) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística (Baseline)** | 0,8312 | 0,6531 | 0,7314 | 0,9586 | 0,7376 |
| **Random Forest (Balanced)** | 0,9610 | 0,7551 | 0,8457 | 0,9580 | 0,8481 |
| **XGBoost (scale_pos_weight)** | 0,4911 | 0,8469 | 0,6217 | 0,9707 | 0,8303 |
| **Random Forest (limiar = 0,3)** | **0,9302** | **0,8163** | **0,8696** | — | — |
| **XGBoost (GridSearchCV - recall)** | 0,1909 | 0,8980 | 0,3148 | — | — |

## 4. Limiar de Decisão e Explicabilidade (SHAP)
- **Limiar escolhido:** `0,3` no **Random Forest (Balanced)**, pois elevou o recall de 0,7551 para **0,8163** mantendo **0,9302** de precisão e alcançando o melhor **F1-score (0,8696)**. Já o GridSearchCV no XGBoost priorizou apenas recall (0,8980), derrubando a precisão para 0,1909 (muitos falsos positivos).
- **SHAP:** As variáveis que mais pesaram nas previsões foram **V14, V4, V12, V10, V11 e V3**. Valores baixos em V14, V12 e V10 e valores altos em V4 e V11 empurram fortemente a previsão para fraude.

## 5. O que foi feito diferente / evoluções
- Utilização de `Pipeline` integrando `StandardScaler` e cada classificador para evitar *data leakage*.
- Comparação direta entre ajuste de limiar no Random Forest e otimização de hiperparâmetros via `GridSearchCV` focado em `recall` no XGBoost.
- Análise de explicabilidade com `shap.TreeExplainer` no modelo final.
