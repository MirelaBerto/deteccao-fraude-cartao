# Detecção de fraude em cartão de crédito

Modelos de classificação que encontram fraudes em transações reais de cartão e explicam cada decisão com SHAP.

## O problema

Na base, só 0,17% das transações são fraude. Um modelo que responde "não é fraude" para tudo teria 99,83% de acurácia e não pegaria nenhuma. Por isso a avaliação olha para a classe de fraude:

- **Recall:** das fraudes reais, quantas o modelo encontrou.
- **Precisão:** das transações marcadas como fraude, quantas eram mesmo.
- **F1:** equilíbrio entre as duas.
- **AP:** resumo da curva de precisão e recall, sem depender do limiar.

## Preparação dos dados

- Remoção de 1081 linhas duplicadas antes da divisão, para a mesma transação não cair no treino e no teste.
- Logaritmo do valor (`np.log1p`), porque há muitas compras pequenas e poucas enormes.
- `Time` transformado em hora do ciclo de 24 h, em seno e cosseno.
- Divisão de 80% para treino e 20% para teste com `stratify`.
- `StandardScaler` dentro do `Pipeline`, ajustado só com o treino.

## Comparação entre os modelos

Resultados da classe de fraude no conjunto de teste, com limiar de 0,5:

| Modelo | Recall | Precisão | F1 | AP |
| --- | --- | --- | --- | --- |
| Regressão logística | 0,874 | 0,056 | 0,105 | 0,681 |
| Random Forest | 0,726 | 0,885 | 0,798 | 0,786 |
| XGBoost | 0,789 | 0,843 | 0,815 | 0,811 |
| XGBoost ajustado | 0,853 | 0,360 | 0,506 | 0,761 |

![Curvas ROC e de precisão e recall](imagens/curvas.png)

O modelo escolhido foi **XGBoost**, por ter o maior AP na validação cruzada do treino. O `GridSearchCV`, com escolha pelo recall, selecionou no XGBoost `learning_rate=0.05`, `max_depth=3`, `scale_pos_weight=599.48`. No teste, essa versão ajustada subiu o recall de 0,789 para 0,853, mas a precisão caiu de 0,843 para 0,360. Escolher só pelo recall aumenta muito os alarmes falsos.

### Undersampling ou oversampling

Validação cruzada no treino, limiar de 0,5:

| Modelo | Recall | Precisão | F1 | AP |
| --- | --- | --- | --- | --- |
| Regressão logística, peso na classe | 0,902 | 0,056 | 0,106 | 0,740 |
| Regressão logística, undersampling | 0,905 | 0,043 | 0,082 | 0,604 |
| Regressão logística, oversampling (SMOTE) | 0,905 | 0,052 | 0,098 | 0,743 |
| XGBoost, peso na classe | 0,825 | 0,884 | 0,854 | 0,846 |
| XGBoost, undersampling | 0,913 | 0,042 | 0,081 | 0,699 |
| XGBoost, oversampling (SMOTE) | 0,828 | 0,708 | 0,763 | 0,829 |

No XGBoost, o undersampling teve o maior recall, mas com precisão de 0,042. O SMOTE quase não mudou o recall e perdeu precisão. Por isso mantive o peso na classe.

## Limiar de decisão

O limiar escolhido foi **0,307**, o que maximiza o F2 (que dá mais importância ao recall) na validação cruzada. No teste:

| Limiar | Recall | Precisão | F1 | Fraudes pegas | Fraudes perdidas | Alarmes falsos | % do valor fraudado pego |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0,5 (padrão) | 0,789 | 0,843 | 0,815 | 75 | 20 | 14 | 74,342 |
| 0,3 (aula) | 0,800 | 0,792 | 0,796 | 76 | 19 | 20 | 74,357 |
| 0,307 (escolhido) | 0,800 | 0,792 | 0,796 | 76 | 19 | 20 | 74,357 |

Com ele, o modelo pegou 76 das 95 fraudes do teste, com 20 alarmes falsos. No limiar padrão de 0,5, foram 75 fraudes e 14 alarmes falsos. O ganho foi pequeno: uma fraude a mais em troca de seis alarmes falsos. O valor também ficou muito perto do 0,3 sugerido na aula.

![Efeito do limiar](imagens/limiar.png)

## O que o SHAP mostrou

As variáveis que mais pesaram nas decisões foram `V14`, `V4`, `V12`, `V10`, `V11`. Na fraude detectada com maior probabilidade, as que mais empurraram para "fraude" foram `V14`, `V10`, `V12`.

![Importância geral pelo SHAP](imagens/shap_geral.png)

![Explicação de uma fraude detectada](imagens/shap_fraude.png)

Na fraude não detectada com menor probabilidade, `V14`, `V12` e `V11` foram as que mais empurraram para "normal". A mesma `V14` que mais denuncia as fraudes também pode escondê-las.

![Explicação de uma fraude não detectada](imagens/shap_perdida.png)

V1 a V28 passaram por PCA para proteger a privacidade. Dá para saber qual variável pesou, mas não o que ela representa.

## O que mudei em relação à aula

- Limiar escolhido por validação cruzada no treino, comparado com o 0,3 da aula, em vez de fixo.
- Remoção de duplicadas antes da divisão.
- `Time` convertido em hora do ciclo.
- Teste de undersampling e SMOTE dentro do pipeline.
- Random Forest também em `Pipeline`, com ajuste de limiar disponível para qualquer modelo.
- Porcentagem do valor fraudado que cada limiar recupera.
- Análise de uma fraude que o modelo não detectou.

## Limitações

- O teste tem só 95 fraudes: diferenças pequenas entre modelos podem ser acaso.
- A base cobre dois dias, sem identificação do cliente, então não dá para criar variáveis de histórico por cartão.

## Como executar

Abra `deteccao_fraude.ipynb` no Google Colab e use **Ambiente de execução > Executar tudo**. A base é lida direto do [link público](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv). Fora do Colab, instale antes com `pip install pandas scikit-learn imbalanced-learn xgboost shap matplotlib`.
