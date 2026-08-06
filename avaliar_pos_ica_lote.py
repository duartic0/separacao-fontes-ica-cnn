import os
import csv
import numpy as np
import soundfile as sf

# Reaproveita a CNN e a avaliação já usadas em integracaoDosMet.py / avaliar_lote.py
from integracaoDosMet import separar_com_cnn, avaliar_separacao, ModeloBSS_Hibrido

PASTA_POS_ICA = r".\dataset_pos_ica"
ARQUIVO_SAIDA_CSV = "resultados/resultados_pos_ica.csv"
MODELO_POS_ICA = "modelos/modelo_bss_pos_ica.pth"

def avaliar_amostra_pos_ica(id_str, pasta=PASTA_POS_ICA, caminho_modelo=MODELO_POS_ICA, nome_pipeline="pos_ica", classe_modelo=ModeloBSS_Hibrido, pasta_fase_referencia=None):
    caminho_mix = os.path.join(pasta, f"mix_{id_str}.wav")
    caminho_tpt = os.path.join(pasta, f"target_{id_str}_trompete.wav")
    caminho_vln = os.path.join(pasta, f"target_{id_str}_violino.wav")

    if not (os.path.exists(caminho_mix) and os.path.exists(caminho_tpt) and os.path.exists(caminho_vln)):
        return None

    # Em dataset_pos_ica, "mix" já é a saída do ICA (pré-calculada); em dataset_final é a mistura crua.
    # A leitura é idêntica nos dois casos: um .wav estéreo de 2 canais.
    entrada, sr = sf.read(caminho_mix, dtype='float32')
    entrada = entrada.T  # [canais, amostras]

    tpt_original, _ = sf.read(caminho_tpt, dtype='float32')
    vln_original, _ = sf.read(caminho_vln, dtype='float32')

    fase_referencia = None
    if pasta_fase_referencia is not None:
        caminho_ref = os.path.join(pasta_fase_referencia, f"mix_{id_str}.wav")
        ref, _ = sf.read(caminho_ref, dtype='float32')
        fase_referencia = ref.T  # [canais, amostras]

    tpt_est, vln_est = separar_com_cnn(entrada, sr, caminho_modelo=caminho_modelo, classe_modelo=classe_modelo, entrada_fase_referencia_np=fase_referencia)

    sdr, sir, sar, _ = avaliar_separacao(
        [tpt_original, vln_original], [tpt_est, vln_est],
        ["Trompete (original)", "Violino (original)"],
        [f"{nome_pipeline}_trompete", f"{nome_pipeline}_violino"],
        verbose=False,
    )
    return sdr, sir, sar

def rodar_lote_pos_ica(n_amostras=None, pasta=PASTA_POS_ICA, caminho_modelo=MODELO_POS_ICA,
                        arquivo_saida=ARQUIVO_SAIDA_CSV, nome_pipeline="pos_ica", classe_modelo=ModeloBSS_Hibrido,
                        pasta_fase_referencia=None):
    arquivos = sorted(f for f in os.listdir(pasta) if f.startswith("mix_") and f.endswith(".wav"))
    ids = [f.replace("mix_", "").replace(".wav", "") for f in arquivos]
    if n_amostras is not None:
        ids = ids[:n_amostras]

    print(f"Avaliando {len(ids)} amostras (pasta='{pasta}', modelo='{caminho_modelo}')...\n")

    linhas = []
    for idx, id_str in enumerate(ids):
        r = avaliar_amostra_pos_ica(id_str, pasta=pasta, caminho_modelo=caminho_modelo, nome_pipeline=nome_pipeline, classe_modelo=classe_modelo, pasta_fase_referencia=pasta_fase_referencia)
        if r is None:
            print(f"[{id_str}] Aviso: arquivos faltando, pulando.")
            continue
        sdr, sir, sar = r
        linhas.append({
            "id": id_str, "pipeline": nome_pipeline,
            "sdr_trompete": sdr[0], "sdr_violino": sdr[1],
            "sir_trompete": sir[0], "sir_violino": sir[1],
            "sar_trompete": sar[0], "sar_violino": sar[1],
        })
        if (idx + 1) % 20 == 0 or (idx + 1) == len(ids):
            print(f"[{idx + 1}/{len(ids)}] processado.")

    if not linhas:
        print("Nenhuma amostra avaliada.")
        return

    with open(arquivo_saida, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=linhas[0].keys())
        writer.writeheader()
        writer.writerows(linhas)

    sdr_tpt = [l["sdr_trompete"] for l in linhas]
    sdr_vln = [l["sdr_violino"] for l in linhas]
    print(f"\nResultados salvos em '{arquivo_saida}'.")
    print(f"{nome_pipeline:10s} | Trompete: {np.mean(sdr_tpt):6.2f} ± {np.std(sdr_tpt):5.2f} dB "
          f"| Violino: {np.mean(sdr_vln):6.2f} ± {np.std(sdr_vln):5.2f} dB | n={len(sdr_tpt)}")

if __name__ == "__main__":
    rodar_lote_pos_ica(n_amostras=None)
