"""
funcoes de leitura e pre-processamento do MIT-BIH Arrhythmia Database
usadas por todos os notebooks do projeto
"""
import os
import numpy as np
import pandas as pd
import wfdb
from scipy import signal as sg
from scipy.stats import skew, kurtosis

FS = 360  # taxa de amostragem do mitdb
JANELA = 126  # amostras pra cada lado do pico R -> 252 amostras = 0.7 s

# divisao inter-paciente de de Chazal et al. (2004), sem os registros com marcapasso (102, 104, 107, 217)
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

# anotacoes do mitdb -> classes AAMI (a classe Q fica de fora, como na maioria dos trabalhos)
AAMI = {
    'N': 'N', 'L': 'N', 'R': 'N', 'e': 'N', 'j': 'N',
    'A': 'S', 'a': 'S', 'J': 'S', 'S': 'S',
    'V': 'V', 'E': 'V',
    'F': 'F',
}
CLASSES = ['N', 'S', 'V', 'F']
SIMBOLOS_BATIMENTO = set('NLRejAaJSVEF/fQ')  # todos os simbolos que sao batimento (pra calcular o rr)


def baixar_mitdb(pasta='dados/mitdb'):
    """baixa a base do physionet (so na primeira vez, ~100 MB)"""
    if not os.path.exists(os.path.join(pasta, '234.dat')):
        os.makedirs(pasta, exist_ok=True)
        wfdb.dl_database('mitdb', pasta)
    return pasta


def filtrar(x, fs=FS, baixa=0.5, alta=40.0, ordem=3):
    """passa-banda butterworth, ida e volta (sosfiltfilt) pra nao deslocar a fase"""
    sos = sg.butter(ordem, [baixa, alta], btype='bandpass', fs=fs, output='sos')
    return sg.sosfiltfilt(sos, x)


def ler_registro(registro, pasta):
    """le o canal MLII filtrado e as anotacoes de um registro"""
    rec = wfdb.rdrecord(os.path.join(pasta, str(registro)))
    ann = wfdb.rdann(os.path.join(pasta, str(registro)), 'atr')
    canal = rec.sig_name.index('MLII')  # no 114 o MLII e o segundo canal
    x = filtrar(rec.p_signal[:, canal])
    return x, np.array(ann.sample), np.array(ann.symbol)


def extrair_batimentos(registro, pasta):
    """
    recorta uma janela de 0.7 s centrada em cada pico R e calcula os intervalos RR
    retorna (janelas_mV, dataframe com rotulo e rr de cada batimento)
    """
    x, amostras, simbolos = ler_registro(registro, pasta)

    eh_bat = np.array([s in SIMBOLOS_BATIMENTO for s in simbolos])
    amostras, simbolos = amostras[eh_bat], simbolos[eh_bat]

    rr = np.diff(amostras) / FS  # em segundos
    rr_pre = np.r_[np.nan, rr]  # rr ate o batimento anterior
    rr_pos = np.r_[rr, np.nan]  # rr ate o proximo
    rr_local = pd.Series(rr_pre).rolling(10, min_periods=1).mean().values  # media dos ultimos 10 rr
    rr_medio_reg = np.nanmean(rr)  # media do registro inteiro (sem usar rotulo nenhum)

    janelas, linhas = [], []
    for i, (pos, sim) in enumerate(zip(amostras, simbolos)):
        if sim not in AAMI:  # Q, marcapasso etc
            continue
        if i == 0 or i == len(amostras) - 1:  # sem rr de um dos lados
            continue
        if pos - JANELA < 0 or pos + JANELA > len(x):
            continue
        janelas.append(x[pos - JANELA:pos + JANELA])
        linhas.append({
            'registro': registro, 'amostra': pos, 'simbolo': sim, 'classe': AAMI[sim],
            'rr_pre': rr_pre[i], 'rr_pos': rr_pos[i], 'rr_local': rr_local[i - 1] if i > 1 else rr_pre[i],
            'rr_medio_reg': rr_medio_reg,
        })
    df = pd.DataFrame(linhas)
    # rr relativos: tiram a diferenca de frequencia cardiaca entre pacientes
    df['rr_pre_rel'] = df['rr_pre'] / df['rr_local']
    df['rr_pos_rel'] = df['rr_pos'] / df['rr_local']
    df['rr_pre_pos'] = df['rr_pre'] / df['rr_pos']
    df['rr_local_rel'] = df['rr_local'] / df['rr_medio_reg']
    df['rr_pre_reg'] = df['rr_pre'] / df['rr_medio_reg']  # comparado com o ritmo medio do paciente
    df['rr_pos_reg'] = df['rr_pos'] / df['rr_medio_reg']
    return np.array(janelas, dtype=np.float32), df


def montar_base(registros, pasta):
    """junta varios registros num array so"""
    X, dfs = [], []
    for r in registros:
        j, d = extrair_batimentos(r, pasta)
        X.append(j)
        dfs.append(d)
    return np.concatenate(X), pd.concat(dfs, ignore_index=True)


def zscore(janelas):
    """normalizacao z-score por batimento"""
    m = janelas.mean(axis=1, keepdims=True)
    s = janelas.std(axis=1, keepdims=True) + 1e-8
    return (janelas - m) / s


RR_COLS = ['rr_pre_rel', 'rr_pos_rel', 'rr_pre_pos', 'rr_local_rel', 'rr_pre_reg', 'rr_pos_reg']  # rr relativos (usados nos dois modelos)
RR_ABS = ['rr_pre', 'rr_pos', 'rr_local']  # rr em segundos


def features_manuais(janelas, df):
    """
    features definidas por conhecimento do dominio pro xgboost
    (rr, amplitudes, largura do qrs, estatisticas e semelhanca com o batimento tipico do paciente)
    """
    c = JANELA  # indice do pico R dentro da janela
    f = pd.DataFrame(index=df.index)

    # intervalos rr
    for col in RR_ABS + RR_COLS:
        f[col] = df[col].values

    # amplitudes (em mV, no sinal filtrado)
    qrs = janelas[:, c - 36:c + 36]  # +-100 ms em volta do R
    f['amp_r'] = janelas[:, c]
    f['amp_max_qrs'] = qrs.max(axis=1)
    f['amp_min_qrs'] = qrs.min(axis=1)
    f['amp_pp_qrs'] = f['amp_max_qrs'] - f['amp_min_qrs']
    f['amp_p'] = janelas[:, c - 90:c - 25].max(axis=1)  # regiao da onda P (250 a 70 ms antes do R)
    f['amp_t_max'] = janelas[:, c + 40:c + 126].max(axis=1)  # regiao da onda T
    f['amp_t_min'] = janelas[:, c + 40:c + 126].min(axis=1)

    # largura do qrs: tempo em que |derivada| fica acima de 20% do maximo perto do R
    d = np.abs(np.diff(qrs, axis=1))
    lim = 0.2 * d.max(axis=1, keepdims=True)
    acima = d > lim
    primeiro = acima.argmax(axis=1)
    ultimo = acima.shape[1] - 1 - acima[:, ::-1].argmax(axis=1)
    f['largura_qrs_ms'] = (ultimo - primeiro) / FS * 1000
    f['energia_qrs'] = (qrs ** 2).sum(axis=1)
    f['area_abs_qrs'] = np.abs(qrs).sum(axis=1) / FS

    # estatisticas do batimento
    f['media'] = janelas.mean(axis=1)
    f['desvio'] = janelas.std(axis=1)
    f['assimetria'] = skew(janelas, axis=1)
    f['curtose'] = kurtosis(janelas, axis=1)

    # semelhanca com o batimento mediano do proprio registro (sem rotulo, so a mediana de tudo)
    jz = zscore(janelas)
    corr = np.zeros(len(df))
    for r in df['registro'].unique():
        idx = np.where(df['registro'].values == r)[0]
        mediana = np.median(jz[idx], axis=0)
        mediana = (mediana - mediana.mean()) / mediana.std()
        corr[idx] = (jz[idx] * mediana).mean(axis=1)  # correlacao de pearson (os dois ja estao em z-score)
    f['corr_mediana_reg'] = corr
    # amplitude e largura relativas a mediana do registro
    for col in ['amp_pp_qrs', 'largura_qrs_ms', 'energia_qrs']:
        f[col + '_rel'] = f[col] / f.groupby(df['registro'].values)[col].transform('median')
    return f
