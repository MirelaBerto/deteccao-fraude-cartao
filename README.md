# Detecção de fraude em cartão de crédito

Modelos de classificação que encontram fraudes em transações reais de cartão e explicam cada decisão com SHAP.

> **Em andamento:** o notebook ainda não foi executado com a base real. Os resultados entram aqui depois da execução.

## O problema

Só cerca de 0,17% das transações da base são fraude. Um modelo que responde "não é fraude" para tudo acerta mais de 99% das vezes e não encontra nenhuma. Por isso a avaliação usa recall, precisão e F1 da classe de fraude, e não a acurácia.

## O que o notebook faz

1. Explora a base e mede o desbalanceamento.
2. Prepara os dados: remove duplicadas, aplica log no valor e divide treino e teste com `stratify`.
3. Compara regressão logística, Random Forest e XGBoost, além de undersampling e SMOTE.
4. Ajusta hiperparâmetros com `GridSearchCV` e escolhe o limiar por validação cruzada.
5. Avalia no conjunto de teste, com curvas ROC e de precisão e recall.
6. Explica as decisões com SHAP.

## Como executar

Abra [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb) no [Google Colab](https://colab.research.google.com/github/MirelaBerto/deteccao-fraude-cartao/blob/main/deteccao_fraude.ipynb) e use **Ambiente de execução > Executar tudo**. A base é lida direto do [link público](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) e não fica no repositório.
