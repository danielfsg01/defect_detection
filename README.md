# Previsão de Defeitos em Semicondutores — SECOM

## 1. Objetivo

Desenvolver um modelo de Machine Learning capaz de estimar a probabilidade de defeito em produtos semicondutores a partir de dados de sensores e variáveis do processo de fabricação.

O projeto utiliza o dataset **SECOM**, disponibilizado no Kaggle, caracterizado por alta dimensionalidade, valores ausentes e forte desbalanceamento entre as classes.

## 2. Tecnologias utilizadas

- Python
- Pandas e NumPy
- Scikit-learn
- XGBoost
- Optuna
- Matplotlib e Seaborn

## 3. Metodologia

1. **Análise exploratória:** investigação das variáveis, valores ausentes e desbalanceamento das classes.
2. **Pré-processamento:** exclusão de identificadores e da variável temporal, análise dos padrões de ausência e imputação dos valores faltantes pela mediana.
3. **Modelagem:** comparação entre Random Forest e XGBoost.
4. **Otimização:** ajuste de hiperparâmetros com Optuna, utilizando Average Precision como métrica objetivo.
5. **Validação:** avaliação por validação cruzada estratificada em cinco folds, utilizando ROC-AUC, PR-AUC e Log Loss.
6. **Calibração:** aplicação de calibração por sigmoid para melhorar a qualidade das probabilidades estimadas.
7. **Avaliação final:** análise no conjunto de teste interno e submissão de probabilidades à competição do Kaggle.

O pipeline de pré-processamento e modelagem foi implementado com Scikit-learn, mantendo a imputação dentro do processo de validação.

## 4. Resultados

O modelo selecionado foi o **XGBoost calibrado**.

### 4.1 Avaliação no teste interno

| Métrica | Resultado |
|---|---:|
| ROC-AUC | 0,6978 |
| PR-AUC (Average Precision) | 0,2368 |
| Log Loss | 0,2244 |

A calibração reduziu o Log Loss das probabilidades out-of-fold de 0,2579 para 0,2250, uma melhora aproximada de 12,8%.

O modelo também apresentou Log Loss inferior ao da referência baseada na prevalência da classe positiva (0,2478).

### 5. Resultado no Kaggle

- **ROC-AUC público: 0,71855**

## 6. Principais desafios

- Forte desbalanceamento entre produtos defeituosos e não defeituosos.
- Alta dimensionalidade e presença de valores ausentes.
- Otimização de hiperparâmetros em um problema com poucos exemplos da classe minoritária.
- Overfitting, evidenciado pela diferença entre as métricas de treino e validação.
- Avaliação e calibração das probabilidades previstas.

## 7. Conclusão

O projeto aplicou técnicas de classificação supervisionada, otimização de hiperparâmetros e calibração de probabilidades a um problema industrial de detecção de defeitos.

Os resultados demonstraram capacidade de discriminação entre as classes e melhoria no Log Loss após a calibração. Entretanto, o overfitting observado na validação cruzada indica que ainda há oportunidades para melhorar a generalização do modelo em dados não vistos.

## 8. Fonte dos dados

[SECOM — Kaggle](https://www.kaggle.com/competitions/secom-defect-detection-challenge)