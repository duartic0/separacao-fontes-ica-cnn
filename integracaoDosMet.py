import os
import numpy as np
import librosa
import soundfile as sf
import torch
import torchaudio
import mir_eval

# Reaproveitando a arquitetura e os pesos já treinados (nenhuma rede nova é treinada aqui)
from treino import ModeloBSS_Hibrido

# =====================================================================
# 1. FUNÇÕES MATEMÁTICAS DO ICA (reaproveitadas de ICA.py)
# =====================================================================

def center(x):
    mean = np.mean(x, axis=1, keepdims=True)
    centered = x - mean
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
# 2. AVALIAÇÃO OBJETIVA (reaproveitada de testar.py / ICA.py)
# =====================================================================

def avaliar_separacao(referencias, estimativas, nomes_referencias, nomes_estimativas, verbose=True):
    """Compara fontes separadas com as originais usando SDR/SIR/SAR (mir_eval).
    Resolve sozinho a ambiguidade de permutação entre estimativa e referência."""
    tamanho_min = min([r.shape[-1] for r in referencias] + [e.shape[-1] for e in estimativas])
    ref = np.stack([r[:tamanho_min] for r in referencias])
    est = np.stack([e[:tamanho_min] for e in estimativas])

    sdr, sir, sar, perm = mir_eval.separation.bss_eval_sources(ref, est)

    if verbose:
        print("\n=== Avaliação Objetiva da Separação (mir_eval) ===")
        for i in range(len(referencias)):
            print(f"Referência '{nomes_referencias[i]}'  <->  Estimativa '{nomes_estimativas[perm[i]]}'")
            print(f"   SDR: {sdr[i]:6.2f} dB   SIR: {sir[i]:6.2f} dB   SAR: {sar[i]:6.2f} dB")
        print("(SDR = qualidade geral | SIR = quanto do outro instrumento vazou | SAR = artefatos introduzidos)\n")
    return sdr, sir, sar, perm

# =====================================================================
# 3. ETAPA 1: SEPARAÇÃO CLÁSSICA (ICA) COMO PRÉ-PROCESSAMENTO
# =====================================================================

def separar_com_ica(caminho_mistura):
    print(f"[ICA] Carregando a mistura: {caminho_mistura}")
    X, sr = librosa.load(caminho_mistura, sr=None, mono=False)

    Xc, _ = center(X)
    Xw, _ = whiten(Xc)

    print("[ICA] Rodando o FastICA...")
    W = fastIca(Xw, alpha=1)
    unMixed = Xw.T.dot(W.T).T

    fonte_1 = unMixed[0, :]
    fonte_2 = unMixed[1, :]

    # Mesma normalização de escala usada em ICA.py
    fonte_1 = fonte_1 / np.max(np.abs(fonte_1))
    fonte_2 = fonte_2 / np.max(np.abs(fonte_2))

    return fonte_1, fonte_2, sr

# =====================================================================
# 4. ETAPA 2: A CNN JÁ TREINADA (pesos de treino.py), AGORA RECEBENDO
#    AS DUAS FONTES DO ICA NO LUGAR DO MIC1/MIC2 DA MISTURA CRUA
# =====================================================================

def separar_com_cnn(entrada_np, sr, caminho_modelo="modelos/modelo_bss_hibrido.pth", classe_modelo=ModeloBSS_Hibrido, entrada_fase_referencia_np=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[CNN] Carregando o modelo já treinado...")

    modelo = classe_modelo().to(device)
    modelo.load_state_dict(torch.load(caminho_modelo, map_location=device, weights_only=True))
    modelo.eval()

    # entrada_np: [2, amostras] -> canal 0 e 1 são fonte_1/fonte_2 do ICA (não mic1/mic2!)
    entrada_wave = torch.from_numpy(entrada_np.astype(np.float32)).unsqueeze(0).to(device)

    stft = torchaudio.transforms.Spectrogram(n_fft=2048, hop_length=512, power=None).to(device)
    stft_complex = stft(entrada_wave)

    magnitude = torch.abs(stft_complex)
    phase = torch.angle(stft_complex)
    log_magnitude = torch.log1p(magnitude * 10.0)

    # Se fornecida, usa a fase de uma mistura de referência (ex: a mistura crua original)
    # em vez da fase da própria entrada -- precisa bater com o que foi usado no treino.
    if entrada_fase_referencia_np is not None:
        referencia_wave = torch.from_numpy(entrada_fase_referencia_np.astype(np.float32)).unsqueeze(0).to(device)
        phase = torch.angle(stft(referencia_wave))

    with torch.no_grad():
        mascaras = modelo(log_magnitude)

    print("[CNN] Máscaras geradas a partir da entrada pré-separada pelo ICA...")

    canal_1 = log_magnitude[:, 0:1, :, :]
    canal_2 = log_magnitude[:, 1:2, :, :]

    est_tpt_log = (mascaras[:, 0:1, :, :] * canal_1) + (mascaras[:, 1:2, :, :] * canal_2)
    est_vln_log = (mascaras[:, 2:3, :, :] * canal_1) + (mascaras[:, 3:4, :, :] * canal_2)

    est_tpt_mag = torch.expm1(est_tpt_log) / 10.0
    est_vln_mag = torch.expm1(est_vln_log) / 10.0

    # Fase da fonte_1 (canal 0) usada como referência, igual à lógica do testar.py
    fase_base = phase[:, 0:1, :, :]
    tpt_complex = est_tpt_mag * torch.exp(1j * fase_base)
    vln_complex = est_vln_mag * torch.exp(1j * fase_base)

    istft = torchaudio.transforms.InverseSpectrogram(n_fft=2048, hop_length=512).to(device)
    tpt_wave = istft(tpt_complex).squeeze().cpu().numpy()
    vln_wave = istft(vln_complex).squeeze().cpu().numpy()

    return tpt_wave, vln_wave

# =====================================================================
# 5. PIPELINE COMPLETO: MISTURA -> ICA -> CNN -> AVALIAÇÃO
# =====================================================================

def pipeline_integrado(caminho_mistura):
    fonte_1, fonte_2, sr = separar_com_ica(caminho_mistura)

    entrada_cnn = np.stack([fonte_1, fonte_2])  # [2, amostras]
    tpt_wave, vln_wave = separar_com_cnn(entrada_cnn, sr)

    sf.write("resultado_integrado_trompete.wav", tpt_wave, sr)
    sf.write("resultado_integrado_violino.wav", vln_wave, sr)
    print("✅ Sucesso! 'resultado_integrado_trompete.wav' e 'resultado_integrado_violino.wav' salvos.")

    # Avaliação Objetiva contra os originais do dataset_final
    pasta = os.path.dirname(caminho_mistura)
    id_str = os.path.basename(caminho_mistura).replace("mix_", "").replace(".wav", "")
    caminho_tpt_original = os.path.join(pasta, f"target_{id_str}_trompete.wav")
    caminho_vln_original = os.path.join(pasta, f"target_{id_str}_violino.wav")

    if os.path.exists(caminho_tpt_original) and os.path.exists(caminho_vln_original):
        tpt_original, _ = sf.read(caminho_tpt_original, dtype='float32')
        vln_original, _ = sf.read(caminho_vln_original, dtype='float32')

        avaliar_separacao(
            referencias=[tpt_original, vln_original],
            estimativas=[tpt_wave, vln_wave],
            nomes_referencias=["Trompete (original)", "Violino (original)"],
            nomes_estimativas=["resultado_integrado_trompete", "resultado_integrado_violino"],
        )
    else:
        print(f"Aviso: não encontrei os originais ({caminho_tpt_original} / {caminho_vln_original}) para avaliar.")

if __name__ == "__main__":
    arquivo_teste = r".\dataset_final\mix_000.wav"

    if os.path.exists(arquivo_teste):
        pipeline_integrado(arquivo_teste)
    else:
        print(f"Erro: Não encontrei o arquivo {arquivo_teste}. Troque pelo nome de um arquivo que exista na sua pasta!")
