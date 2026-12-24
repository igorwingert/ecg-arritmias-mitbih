# Classificação de arritmias em ECG com avaliação inter-paciente

**XGBoost com features manuais × CNN 1D na base MIT-BIH**

Projeto final do Bootcamp de Aprendizado de Máquina do LAMIA (UTFPR) — Igor Gabriel Wingert

> 🎥 Pitch (3 min): [pitch/pitch_ecg_arritmias.mp4](pitch/pitch_ecg_arritmias.mp4)

---

## O problema

Um Holter de 24 h registra cerca de 100 mil batimentos, e analisar isso à mão é demorado e cansativo. Este projeto classifica cada batimento do ECG em uma das quatro classes do padrão AAMI:

| Classe | O que é | % da base |
|---|---|---|
| **N** | normal (inclui bloqueios de ramo) | ~89% |
| **S** | ectópico supraventricular (ex.: extrassístole atrial) | ~2,8% |
| **V** | ectópico ventricular (ex.: extrassístole ventricular) | ~7% |
| **F** | fusão de normal com ventricular | ~0,8% |

O ponto central é **como avaliar**. Muitos trabalhos relatam mais de 99% de acurácia, mas sorteiam os batimentos entre treino e teste, então o mesmo paciente aparece dos dois lados. Aqui treino e teste são separados **por registro** (divisão DS1/DS2 de de Chazal et al., 2004), que é bem mais próximo do uso real.

## Resultados (DS2, 22 registros fora do treino)

| Modelo | F1 macro | F1 macro (N, S, V) | Acurácia | Recall N | Recall S | Recall V | Recall F |
|---|---|---|---|---|---|---|---|
| XGBoost (features manuais) | 0,553 | 0,731 | 90,4% | 0,927 | 0,516 | 0,904 | 0,021 |
| CNN 1D (sinal + RR) | 0,472 | 0,622 | 89,3% | 0,927 | 0,138 | **0,957** | 0,046 |
| **Ensemble (média das probabilidades)** | **0,572** | **0,753** | **90,7%** | **0,930** | **0,559** | 0,895 | 0,046 |

Metas da proposta: recall V ≥ 0,85 ✔ · recall S ≥ 0,50 ✔ (com ressalva, ver abaixo) · F1 macro ≥ 0,60 ✘ (0,572)

> **Ressalva sobre o recall de S:** duas features de RR (`rr_pre_reg` e `rr_pos_reg`) foram criadas depois de analisar erros do próprio DS2. Sem elas, o F1 macro do XGBoost na validação do DS1 não muda (0,561 sem, 0,560 com), mas no DS2 o recall de S cai de 0,516 para 0,289. A comparação está no fim do notebook 02.

![comparação](figuras/04_comparacao_modelos.png)

A meta de F1 macro não foi atingida por causa da classe **F**: no treino quase todos os batimentos F vêm de um único paciente (registro 208) e no teste de outro (213), então o modelo praticamente não tem como generalizar. Sem a classe F, o F1 macro (N, S, V) do ensemble é 0,753.

### Intra-paciente × inter-paciente

Mesmos modelos e hiperparâmetros, só muda a divisão dos dados:

| Modelo | Divisão | Acurácia | F1 macro | Recall S | Recall F |
|---|---|---|---|---|---|
| XGBoost | intra-paciente (batimentos sorteados) | 95,6% | 0,777 | 0,958 | 0,898 |
| XGBoost | inter-paciente (DS2) | 90,8% | 0,550 | 0,440 | 0,018 |
| CNN 1D | intra-paciente (batimentos sorteados) | 98,0% | 0,863 | 0,735 | 0,691 |
| CNN 1D | inter-paciente (DS2) | 86,9% | 0,468 | 0,245 | 0,041 |

_(nesta tabela os dois cenários usam argmax, sem o ajuste de pesos por classe)_

![intra vs inter](figuras/04_intra_vs_inter.png)

Com os batimentos misturados, a CNN parece quase perfeita. Com pacientes novos, o F1 macro cai pela metade. A CNN é a que mais cai, porque aprende a **forma** do batimento, e a forma é justamente o que mais muda de um paciente para outro.

### O que cada modelo olha

| XGBoost (SHAP) | CNN 1D (Grad-CAM) |
|---|---|
| ![shap](figuras/02_xgb_shap_importancia.png) | ![gradcam](figuras/03_gradcam_por_classe.png) |

- **V**: os dois modelos usam a forma do QRS (alargado e diferente do batimento típico do paciente). É a classe mais fácil.
- **S**: a forma é quase igual à do N, o que diferencia é o tempo (o batimento chega antes da hora). No XGBoost a feature mais importante para S é o RR anterior relativo ao ritmo médio do paciente.
- O registro 232 concentra 75% dos batimentos S do teste, e neles os S vêm em sequência (taquicardia atrial) e não isolados como no treino. É ali que a maior parte dos erros de S acontece.

## Metodologia

1. **Dados**: MIT-BIH Arrhythmia Database (PhysioNet), canal MLII, 360 Hz. Os 4 registros com marcapasso (102, 104, 107, 217) foram removidos.
2. **Divisão**: DS1 (22 registros, ~51 mil batimentos) para treino e validação; DS2 (22 registros, ~50 mil batimentos) para o teste. Os registros 201 (DS1) e 202 (DS2) são do mesmo paciente. Sem o 202, o F1 macro do ensemble vai de 0,572 para 0,577.
3. **Pré-processamento**: passa-banda Butterworth de 0,5 a 40 Hz (ida e volta), janela de 0,7 s (252 amostras) centrada no pico R anotado, z-score por batimento, intervalos RR (anterior, posterior, média local dos últimos 10 e média do registro) e mapeamento para as classes AAMI.
4. **XGBoost**: 24 features (6 RR relativos, amplitudes, largura e energia do QRS, estatísticas, correlação com o batimento mediano do próprio registro e medidas relativas ao registro). Árvores rasas (profundidade 2, 500 árvores) e `sample_weight` balanceado.
5. **CNN 1D**: 3 blocos de (Conv1D + BatchNorm + ReLU) ×2 + MaxPooling, GlobalAveragePooling, os 6 RR relativos concatenados antes da camada densa e saída softmax. Pesos de classe (raiz do balanceado) e augmentation leve (escala ±10% e ruído).
6. **Validação**: profundidade, número de épocas, pesos por classe e peso do ensemble foram escolhidos com validação cruzada **por paciente** dentro do DS1 (`GroupKFold` pelo registro). A exceção são as duas features de RR citadas na ressalva acima, criadas depois de olhar erros do DS2.

## Estrutura

```
├── notebooks/
│   ├── 01_exploracao_preprocessamento.ipynb   # download, filtro, janelas, RR, classes AAMI
│   ├── 02_xgboost.ipynb                        # features manuais, validação por paciente, SHAP
│   ├── 03_cnn1d.ipynb                          # CNN 1D, validação por paciente, Grad-CAM
│   └── 04_comparacao_intra_inter.ipynb        # XGBoost x CNN x ensemble e intra x inter-paciente
├── src/
│   ├── dados.py       # leitura, filtro, recorte dos batimentos, RR e features manuais
│   ├── cnn.py         # arquitetura e funções de treino da CNN
│   └── graficos.py    # estilo e cores fixas por classe
├── modelos/           # xgboost.json e cnn1d.keras treinados no DS1
├── resultados/        # métricas (json/csv) e probabilidades salvas
├── figuras/           # todas as figuras geradas pelos notebooks
├── pitch/             # vídeo do pitch
└── requirements.txt
```

## Como rodar

**Local**

```bash
git clone https://github.com/igorwingert/ecg-arritmias-mitbih.git
cd ecg-arritmias-mitbih
pip install -r requirements.txt
jupyter notebook
```

Rode os notebooks na ordem (01 → 04). O 01 baixa a base do PhysioNet automaticamente na primeira vez (~100 MB em `dados/mitdb`).

**Google Colab**

```python
!git clone https://github.com/igorwingert/ecg-arritmias-mitbih.git
%cd ecg-arritmias-mitbih/notebooks
!pip install -q wfdb shap
```

**Tempo de execução (CPU, 2 núcleos)**: 01 e 02 levam poucos minutos. A validação cruzada da CNN (notebook 03) leva ~50 min, por isso as previsões de cada época já estão salvas em `resultados/cnn_oof_ds1_por_epoca.npy` e o notebook só refaz se o arquivo for apagado. Em GPU tudo roda bem mais rápido.

**Usar os modelos treinados**

```python
import xgboost as xgb, keras
xgb_model = xgb.XGBClassifier(); xgb_model.load_model('modelos/xgboost.json')
cnn = keras.models.load_model('modelos/cnn1d.keras')
# as entradas são geradas por src/dados.py (features_manuais para o XGBoost; zscore + log dos RR_COLS para a CNN)
```

## Limitações e próximos passos

- A classe F não generaliza: são praticamente dois pacientes no total, um em cada base.
- O recall de S depende muito de um paciente (232). A precisão de S ainda é baixa (~0,30): muitos N viram S.
- As posições dos picos R vêm das anotações dos cardiologistas. Em um sistema real seria necessário um detector de QRS (ex.: Pan-Tompkins), o que pode piorar um pouco os resultados.
- Ideias: dar à CNN o batimento típico do próprio paciente como segundo canal (a feature mais importante do XGBoost é justamente essa comparação), testar na base INCART e adaptar o modelo a cada paciente com poucos batimentos rotulados.

## Referências

- Moody GB, Mark RG. _The impact of the MIT-BIH Arrhythmia Database_. IEEE Eng. in Med. and Biol., 2001. Base: https://physionet.org/content/mitdb/1.0.0/
- de Chazal P, O'Dwyer M, Reilly RB. _Automatic classification of heartbeats using ECG morphology and heartbeat interval features_. IEEE Trans. Biomed. Eng., 2004.
- ANSI/AAMI EC57: _Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms_.
- Selvaraju RR et al. _Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization_. ICCV, 2017.
- Lundberg SM, Lee SI. _A Unified Approach to Interpreting Model Predictions_ (SHAP). NeurIPS, 2017.
