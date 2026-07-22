import numpy as np
import librosa
import soundfile as sf
import os
import mir_eval

def avaliar_separacao(referencias, estimativas, nomes_referencias, nomes_estimativas):
    """Compara fontes separadas com as originais usando SDR/SIR/SAR (mir_eval).
    Resolve sozinho a ambiguidade de permutação entre estimativa e referência."""
    tamanho_min = min([r.shape[-1] for r in referencias] + [e.shape[-1] for e in estimativas])
    ref = np.stack([r[:tamanho_min] for r in referencias])
    est = np.stack([e[:tamanho_min] for e in estimativas])

    sdr, sir, sar, perm = mir_eval.separation.bss_eval_sources(ref, est, compute_permutation=True)

    print("\n=== Avaliação Objetiva da Separação (mir_eval) ===")
    for i in range(len(referencias)):
        print(f"Referência '{nomes_referencias[i]}'  <->  Estimativa '{nomes_estimativas[perm[i]]}'")
        print(f"   SDR: {sdr[i]:6.2f} dB   SIR: {sir[i]:6.2f} dB   SAR: {sar[i]:6.2f} dB")
    print("(SDR = qualidade geral | SIR = quanto do outro instrumento vazou | SAR = artefatos introduzidos)\n")
    return sdr, sir, sar, perm

# =====================================================================
# 1. FUNÇÕES MATEMÁTICAS DO ICA
# =====================================================================

def center(x):
    mean = np.mean(x, axis=1, keepdims=True)
    centered =  x - mean
    return centered, mean

def covariance(x):
    mean = np.mean(x, axis=1, keepdims=True)
    n = np.shape(x)[1] - 1
    m = x - mean
    return (m.dot(m.T)) / n

def whiten(x):
    coVarM = covariance(x)
    U, S, V = np.linalg.svd(coVarM)
    d = np.diag(1.0 / np.sqrt(S))
    whiteM = np.dot(U, np.dot(d, U.T))
    Xw = np.dot(whiteM, x)
    return Xw, whiteM

def fastIca(signals, alpha=1, thresh=1e-8, iterations=5000):
    m, n = signals.shape
    W = np.random.rand(m, m)

    for c in range(m):
        w = W[c, :].copy().reshape(m, 1)
        w = w / np.sqrt((w ** 2).sum())

        i = 0
        lim = 100
        while ((lim > thresh) & (i < iterations)):
            ws = np.dot(w.T, signals)
            wg = np.tanh(ws * alpha).T
            wg_ = (1 - np.square(np.tanh(ws))) * alpha
            wNew = (signals * wg.T).mean(axis=1) - wg_.mean() * w.squeeze()
            wNew = wNew - np.dot(np.dot(wNew, W[:c].T), W[:c])
            wNew = wNew / np.sqrt((wNew ** 2).sum())
            lim = np.abs(np.abs((wNew * w).sum()) - 1)
            w = wNew
            i += 1

        W[c, :] = w.T
    return W

# =====================================================================
# 2. PIPELINE DE PROCESSAMENTO DO ÁUDIO
# =====================================================================

# 1. Caminho atualizado do seu dataset!
# Substitua 'NOME_DO_ARQUIVO.wav' pelo nome de um dos seus áudios de mistura
caminho_mistura = r'C:\Users\gdf23\Documents\IC_Dataset\dataset_final\mix_000.wav'

print(f"Carregando o áudio: {caminho_mistura}...")

# Carrega a onda bruta no domínio do tempo preservando o estéreo (2 canais) e a taxa de amostragem original
X, sr = librosa.load(caminho_mistura, sr=None, mono=False)
print(f"Dimensão da matriz de entrada (X): {X.shape}")

# Passo A: Centralizar os sinais (média zero)
Xc, meanX = center(X)

# Passo B: Branquear os sinais (Whitening)
Xw, whiteM = whiten(Xc)

print("Rodando o algoritmo FastICA...")
# Passo C: Executar o FastICA para encontrar a matriz de desmistura (W)
W = fastIca(Xw, alpha=1)

# Passo D: Desmisturar (Multiplicar a matriz W pela matriz X branqueada)
unMixed = Xw.T.dot(W.T)

# Volta a matriz para o formato (canais, amostras) para processar o áudio
unMixed = unMixed.T

# =====================================================================
# 3. TRATANDO AS AMBIGUIDADES E SALVANDO
# =====================================================================

print("Separando os canais e normalizando a escala...")
fonte_1 = unMixed[0, :]
fonte_2 = unMixed[1, :]

# Ambiguidade de Escala: Normalizamos as formas de onda para que o pico bata em 1.0 ou -1.0
# Isso garante que o áudio não saia muito baixo ou distorcido
fonte_1 = fonte_1 / np.max(np.abs(fonte_1))
fonte_2 = fonte_2 / np.max(np.abs(fonte_2))

# Ambiguidade de Permutação: Salvamos os dois arquivos. 
# Como o ICA não sabe quem é quem, você terá que ouvir para saber qual é o trompete e qual o violino!
sf.write('saida_estimada_A.wav', fonte_1, sr)
sf.write('saida_estimada_B.wav', fonte_2, sr)

print("Processo concluído! Os arquivos 'saida_estimada_A.wav' e 'saida_estimada_B.wav' foram salvos na mesma pasta do script.")

# =====================================================================
# 4. AVALIAÇÃO OBJETIVA (comparação com os áudios originais)
# =====================================================================
pasta = os.path.dirname(caminho_mistura)
id_str = os.path.basename(caminho_mistura).replace("mix_", "").replace(".wav", "")
caminho_tpt_original = os.path.join(pasta, f"target_{id_str}_trompete.wav")
caminho_vln_original = os.path.join(pasta, f"target_{id_str}_violino.wav")

if os.path.exists(caminho_tpt_original) and os.path.exists(caminho_vln_original):
    tpt_original, _ = sf.read(caminho_tpt_original, dtype='float32')
    vln_original, _ = sf.read(caminho_vln_original, dtype='float32')

    avaliar_separacao(
        referencias=[tpt_original, vln_original],
        estimativas=[fonte_1, fonte_2],
        nomes_referencias=["Trompete (original)", "Violino (original)"],
        nomes_estimativas=["saida_estimada_A", "saida_estimada_B"],
    )
else:
    print(f"Aviso: não encontrei os originais ({caminho_tpt_original} / {caminho_vln_original}) para avaliar.")