import torch
import torchaudio
import soundfile as sf
import numpy as np
import os
import mir_eval

# Importe a classe do seu modelo (ajuste 'treino' para o nome do arquivo onde a classe está, se for diferente)
from treino import ModeloBSS_Hibrido

def avaliar_separacao(referencias, estimativas, nomes_referencias, nomes_estimativas):
    """Compara fontes separadas com as originais usando SDR/SIR/SAR (mir_eval).
    Resolve sozinho a ambiguidade de permutação entre estimativa e referência."""
    tamanho_min = min([r.shape[-1] for r in referencias] + [e.shape[-1] for e in estimativas])
    ref = np.stack([r[:tamanho_min] for r in referencias])
    est = np.stack([e[:tamanho_min] for e in estimativas])

    sdr, sir, sar, perm = mir_eval.separation.bss_eval_sources(ref, est)

    print("\n=== Avaliação Objetiva da Separação (mir_eval) ===")
    for i in range(len(referencias)):
        print(f"Referência '{nomes_referencias[i]}'  <->  Estimativa '{nomes_estimativas[perm[i]]}'")
        print(f"   SDR: {sdr[i]:6.2f} dB   SIR: {sir[i]:6.2f} dB   SAR: {sar[i]:6.2f} dB")
    print("(SDR = qualidade geral | SIR = quanto do outro instrumento vazou | SAR = artefatos introduzidos)\n")
    return sdr, sir, sar, perm

def separar_audio(caminho_mistura, caminho_modelo="modelos/modelo_bss_hibrido.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Preparando o estúdio mágico...")

    # 1. Carregar o Modelo
    modelo = ModeloBSS_Hibrido().to(device)
    modelo.load_state_dict(torch.load(caminho_modelo, map_location=device, weights_only=True))
    modelo.eval() # Muito importante: desliga o Dropout para o teste!

    # 2. Carregar o áudio da Mistura
    mix_np, sr = sf.read(caminho_mistura, dtype='float32')
    if mix_np.ndim == 1:
        mix_np = np.expand_dims(mix_np, axis=0)
    else:
        mix_np = mix_np.T # Garante formato [Canais, Amostras]
        
    mix_wave = torch.from_numpy(mix_np).unsqueeze(0).to(device) # Adiciona a dimensão do Batch: [1, 2, Amostras]

    # 3. Extrair Espectrograma (Igual ao Dataset)
    stft = torchaudio.transforms.Spectrogram(n_fft=2048, hop_length=512, power=None).to(device)
    stft_complex = stft(mix_wave)

    magnitude = torch.abs(stft_complex)
    phase = torch.angle(stft_complex)
    
    # Aplica a mesma compressão do treino
    log_magnitude = torch.log1p(magnitude * 10.0)

    # 4. A Rede Trabalha (Inference)
    with torch.no_grad(): # Desliga o cálculo de gradientes para economizar memória e ficar rápido
        mascaras = modelo(log_magnitude) # Retorna [1, 4, Freq, Tempo]

    print("Máscaras geradas. Reconstruindo os instrumentos...")

    # 5. Aplicar o Filtro Espacial
    mic_1 = log_magnitude[:, 0:1, :, :]
    mic_2 = log_magnitude[:, 1:2, :, :]

    est_tpt_log = (mascaras[:, 0:1, :, :] * mic_1) + (mascaras[:, 1:2, :, :] * mic_2)
    est_vln_log = (mascaras[:, 2:3, :, :] * mic_1) + (mascaras[:, 3:4, :, :] * mic_2)

    # 6. Desfazer a Matemática
    # Reverte o log1p usando expm1 (exponencial menos 1) e divide por 10
    est_tpt_mag = torch.expm1(est_tpt_log) / 10.0
    est_vln_mag = torch.expm1(est_vln_log) / 10.0

    # Para voltar a ser áudio, precisamos da Fase. 
    # Usaremos a fase do Mic 1 como referência para os dois instrumentos.
    fase_base = phase[:, 0:1, :, :]

    # Recria o tensor complexo: Magnitude * e^(i * Fase)
    tpt_complex = est_tpt_mag * torch.exp(1j * fase_base)
    vln_complex = est_vln_mag * torch.exp(1j * fase_base)

    # 7. ISTFT (De volta para o Tempo!)
    istft = torchaudio.transforms.InverseSpectrogram(n_fft=2048, hop_length=512).to(device)
    
    tpt_wave = istft(tpt_complex).squeeze().cpu().numpy()
    vln_wave = istft(vln_complex).squeeze().cpu().numpy()

    # 8. Salvar os resultados
    sf.write("resultado_trompete.wav", tpt_wave, sr)
    sf.write("resultado_violino.wav", vln_wave, sr)

    print("✅ Sucesso! Vá na pasta do seu projeto e escute os arquivos gerados.")

    # 9. Avaliação Objetiva: compara com os áudios originais (ground truth) do dataset_final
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
            nomes_estimativas=["resultado_trompete", "resultado_violino"],
        )
    else:
        print(f"Aviso: não encontrei os originais ({caminho_tpt_original} / {caminho_vln_original}) para avaliar.")

if __name__ == "__main__":
    # Escolha um arquivo da sua pasta dataset_final para testar.
    # Exemplo: se você tem um arquivo "mix_005.wav", coloque o caminho dele abaixo.
    arquivo_teste = r".\dataset_final\mix_001.wav" 
    
    # Verifica se o arquivo existe antes de rodar
    if os.path.exists(arquivo_teste):
        separar_audio(arquivo_teste)
    else:
        print(f"Erro: Não encontrei o arquivo {arquivo_teste}. Troque pelo nome de um arquivo que exista na sua pasta!")