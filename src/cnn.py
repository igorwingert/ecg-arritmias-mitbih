"""arquitetura da CNN 1D e funcoes de treino (usadas nos notebooks 03 e 04)"""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.utils.class_weight import compute_class_weight

from src.dados import RR_COLS


def modelo(n_rr=len(RR_COLS)):
    """3 blocos de (Conv1D + BN + ReLU) x2 + MaxPool, GAP, concatena o rr, densa e softmax"""
    ent = keras.Input((252, 1), name='batimento')
    rr = keras.Input((n_rr,), name='rr')
    x = ent
    for i, (f, k) in enumerate([(32, 7), (64, 5), (128, 3)]):  # kernel maior no comeco (7 amostras ~ 20 ms)
        x = layers.Conv1D(f, k, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.Conv1D(f, k, padding='same', use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU(name=f'ativ_bloco{i + 1}')(x)  # nome pra achar a camada no grad-cam
        x = layers.MaxPooling1D(2)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Concatenate()([x, rr])  # forma aprendida + rr
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(4, activation='softmax')(x)
    m = keras.Model([ent, rr], out)
    m.compile(keras.optimizers.Adam(1e-3), 'sparse_categorical_crossentropy')
    return m


def aug(x):
    """augmentation leve: escala +-10% e ruido gaussiano pequeno"""
    esc = np.random.uniform(0.9, 1.1, (len(x), 1)).astype('float32')
    return x * esc + np.random.normal(0, 0.05, x.shape).astype('float32')


def pesos_classe(y):
    """pesos balanceados suavizados com raiz (o balanceado puro deixa o F com peso ~30 e o treino fica instavel)"""
    cw = compute_class_weight('balanced', classes=np.arange(4), y=y)
    return dict(enumerate(np.sqrt(cw)))
