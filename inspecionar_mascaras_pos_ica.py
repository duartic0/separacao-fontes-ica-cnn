import numpy as np
import soundfile as sf
import torch
import torchaudio

from treino import ModeloBSS_Hibrido

PASTA_POS_ICA = r".\dataset_pos_ica"
MODELO_POS_ICA = "modelos/modelo_bss_pos_ica_sasdr.pth"

NOMES = [
    "mask0 (ramo_A, peso canal_0)",
    "mask1 (ramo_A, peso canal_1)",
    "mask2 (ramo_B, peso canal_0)",
    "mask3 (ramo_B, peso canal_1)",
]


def inspecionar(id_str, modelo, stft, device):
    caminho_mix = f"{PASTA_POS_ICA}/mix_{id_str}.wav"
    entrada, sr = sf.read(caminho_mix, dtype='float32')
    entrada = entrada.T
    mix_wave = torch.from_numpy(entrada.astype(np.float32)).unsqueeze(0).to(device)

    stft_complex = stft(mix_wave)
    magnitude = torch.abs(stft_complex)
    log_magnitude = torch.log1p(magnitude * 10.0)

    with torch.no_grad():
        mascaras = modelo(log_magnitude)  # [1, 4, freq, tempo]

    print(f"\n=== amostra {id_str} ===")
    for i in range(4):
        m = mascaras[0, i]
        hist = torch.histc(m, bins=5, min=0, max=1)
        total = m.numel()
        faixas = [f"{100 * h.item() / total:5.1f}%" for h in hist]
        print(f"  {NOMES[i]:28s} | média={m.mean().item():.4f} desvio={m.std().item():.4f} "
              f"min={m.min().item():.4f} max={m.max().item():.4f}")
        print(f"    {'':28s}   distribuição [0-.2, .2-.4, .4-.6, .6-.8, .8-1.0]: {faixas}")


if __name__ == "__main__":
    device = torch.device("cpu")
    modelo = ModeloBSS_Hibrido().to(device)
    modelo.load_state_dict(torch.load(MODELO_POS_ICA, map_location=device, weights_only=True))
    modelo.eval()
    stft = torchaudio.transforms.Spectrogram(n_fft=2048, hop_length=512, power=None).to(device)

    # 000, 001, 002 = padrão maioria (conforme diagnóstico anterior);
    # tentamos achar uma amostra do grupo minoria também, mas sem saber os ids exatos aqui,
    # só olhamos mais amostras do início pra ter uma amostragem razoável.
    for id_str in ["000", "001", "002", "003", "004"]:
        inspecionar(id_str, modelo, stft, device)
