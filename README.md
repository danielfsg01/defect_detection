# Previsão de Defeitos em Semicondutores — SECOM

## 1. Objetivo

Desenvolver um modelo de Machine Learning capaz de estimar a probabilidade de defeito em produtos semicondutores a partir de dados de sensores e variáveis do processo de fabricação.

O projeto utiliza o dataset **SECOM**, disponibilizado no Kaggle, caracterizado por alta dimensionalidade, valores ausentes e forte desbalanceamento entre as classes.

## 2. Tecnologias utilizadas

- Python
- Pandas e NumPy
- Scikit-learn
- XGBoost
- ExtraTrees
- Permutation Importance
- CalibratedClassifier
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
8. **Novo estudo de features:** análise nas métricas de avaliação a partir de remoção ou inclusão de novas features, alem de rodar o modelo XGBoost Calibrado sem tratativa de NA's.
9. **Modelo ExtraTrees:** análise no conjunto teste interno e submissão de probabilidade à competição do Kaggle utilizando o modelo ExtraTrees (utilizando Permutation Importance)


## 4. Resultados

O modelo selecionado no primeiro estudo foi o **XGBoost calibrado**. Em sequência após os estudos e novas tentativas, existiu uma melhora ao rodar o modelo **ExtraTrees** com aplicação de permutation importance e seleção de features relevantes (importantes).

### 4.1 Avaliação no teste interno

#### 4.1.2 Resultados dos modelos estudados

1. XGBoost Calibrado (presente no notebook defect_detection.ipynb)
| Métrica | Resultado |
|---|---:|
| ROC-AUC | 0,7486 |
| PR-AUC (Average Precision) | 0,2613 |
| Log Loss | 0,2269 |

2. ExtraTrees (presento no notebook new.ipynb)
| Métrica | Resultado |
|---|---:|
| ROC-AUC | 0,7498 |
| PR-AUC (Average Precision) | 0,1570 |
| Log Loss | 0,2359 |


### 5. Resultado no Kaggle

1. **XGBoost Calibrado** : **ROC-AUC público: 0,7272**
2. **ExtraTrees** : **ROC-AUC público: 0,7484**

## 6. Principais desafios

- Forte desbalanceamento entre produtos defeituosos e não defeituosos.
- Alta dimensionalidade e presença de valores ausentes.
- Otimização de hiperparâmetros em um problema com poucos exemplos da classe minoritária.
- Overfitting, evidenciado pela diferença entre as métricas de treino e validação.
- Avaliação e calibração das probabilidades previstas.

## 7. Conclusão

O projeto aplicou técnicas de classificação supervisionada, otimização de hiperparâmetros e calibração de probabilidades a um problema industrial de detecção de defeitos.

Os resultados demonstraram capacidade de discriminação entre as classes e melhoria no Log Loss após a calibração para o modelo XGBoost. Entretanto, o overfitting observado na validação cruzada indica que ainda há oportunidades para melhorar a generalização do modelo em dados não vistos. 

O resultado da submissão modelo ExtraTrees em comparação a submissão modelo XGBoost Calibrado foi melhor apesar de os resultados para os testes internos dos dois não apresentarem
diferenças tão significativas. Inclusive os valores de Log Loss para o modelo ExtraTrees foi maior se comparado ao modelo XGBoost Calibrado. No entanto, fica evidente que o modelo XGBoost Calibrado se sobreajustou mais ao dados, ou seja, o modelo ExtraTrees generalizou melhor no conjunto de testes da competição.

## 8. Próximos passos

Com o objetivo de melhorar o desempenho na competição como possíveis próximos passos temos:
- estudo da redundância das features;
- remoção de features redundantes;
- redução do overfitting dos modelos.

## 9. Fonte dos dados

[SECOM — Kaggle](https://www.kaggle.com/competitions/secom-defect-detection-challenge)