import os
import csv
import numpy as np
import soundfile as sf
import torch

# Reaproveita tudo que já existe em integracaoDosMet.py (ICA, CNN e avaliação)
from integracaoDosMet import separar_com_ica, separar_com_cnn, avaliar_separacao

PASTA_DATASET = r".\dataset_final"
ARQUIVO_SAIDA_CSV = "resultados/resultados_lote.csv"

def carregar_mistura_crua(caminho_mistura):
    """Lê a mistura estéreo tal como ela é (mic1/mic2), sem nenhum pré-processamento."""
    mix_np, sr = sf.read(caminho_mistura, dtype='float32')
    if mix_np.ndim == 1:
        mix_np = np.expand_dims(mix_np, axis=0)
    else:
        mix_np = mix_np.T  # [Canais, Amostras]
    return mix_np, sr

def avaliar_amostra(id_str):
    caminho_mistura = os.path.join(PASTA_DATASET, f"mix_{id_str}.wav")
    caminho_tpt_original = os.path.join(PASTA_DATASET, f"target_{id_str}_trompete.wav")
    caminho_vln_original = os.path.join(PASTA_DATASET, f"target_{id_str}_violino.wav")

    if not (os.path.exists(caminho_tpt_original) and os.path.exists(caminho_vln_original)):
        print(f"[{id_str}] Aviso: originais não encontrados, pulando.")
        return None

    tpt_original, _ = sf.read(caminho_tpt_original, dtype='float32')
    vln_original, _ = sf.read(caminho_vln_original, dtype='float32')
    referencias = [tpt_original, vln_original]
    nomes_referencias = ["Trompete (original)", "Violino (original)"]

    resultados = {}

    # --- Pipeline 1: CNN sozinha, recebendo a mistura crua (mic1/mic2) ---
    mix_raw, sr = carregar_mistura_crua(caminho_mistura)
    tpt_cnn, vln_cnn = separar_com_cnn(mix_raw, sr)
    sdr, sir, sar, _ = avaliar_separacao(
        referencias, [tpt_cnn, vln_cnn], nomes_referencias,
        ["cnn_trompete", "cnn_violino"], verbose=False,
    )
    resultados["cnn"] = {"sdr": sdr, "sir": sir, "sar": sar}

    # --- Pipeline 2: ICA sozinho ---
    fonte_1, fonte_2, sr = separar_com_ica(caminho_mistura)
    sdr, sir, sar, _ = avaliar_separacao(
        referencias, [fonte_1, fonte_2], nomes_referencias,
        ["ica_A", "ica_B"], verbose=False,
    )
    resultados["ica"] = {"sdr": sdr, "sir": sir, "sar": sar}

    # --- Pipeline 3: Integrado (ICA -> CNN) ---
    entrada_cnn = np.stack([fonte_1, fonte_2])
    tpt_int, vln_int = separar_com_cnn(entrada_cnn, sr)
    sdr, sir, sar, _ = avaliar_separacao(
        referencias, [tpt_int, vln_int], nomes_referencias,
        ["integrado_trompete", "integrado_violino"], verbose=False,
    )
    resultados["integrado"] = {"sdr": sdr, "sir": sir, "sar": sar}

    return resultados

def rodar_lote(n_amostras=None):
    arquivos = sorted(f for f in os.listdir(PASTA_DATASET) if f.startswith("mix_") and f.endswith(".wav"))
    ids = [f.replace("mix_", "").replace(".wav", "") for f in arquivos]
    if n_amostras is not None:
        ids = ids[:n_amostras]

    print(f"Avaliando {len(ids)} amostras em 3 pipelines (CNN, ICA, Integrado)...\n")

    linhas = []
    for idx, id_str in enumerate(ids):
        print(f"[{idx + 1}/{len(ids)}] Processando amostra {id_str}...")
        try:
            r = avaliar_amostra(id_str)
        except Exception as e:
            print(f"[{id_str}] Erro ao processar: {e}")
            continue
        if r is None:
            continue
        for pipeline, m in r.items():
            linhas.append({
                "id": id_str,
                "pipeline": pipeline,
                "sdr_trompete": m["sdr"][0], "sdr_violino": m["sdr"][1],
                "sir_trompete": m["sir"][0], "sir_violino": m["sir"][1],
                "sar_trompete": m["sar"][0], "sar_violino": m["sar"][1],
            })

    if not linhas:
        print("Nenhuma amostra avaliada com sucesso.")
        return

    with open(ARQUIVO_SAIDA_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=linhas[0].keys())
        writer.writeheader()
        writer.writerows(linhas)
    print(f"\nResultados por amostra salvos em '{ARQUIVO_SAIDA_CSV}'.")

    # --- Resumo agregado (média e desvio padrão por pipeline) ---
    print("\n=== RESUMO (média ± desvio padrão de SDR em dB, sobre as amostras avaliadas) ===")
    for pipeline in ["cnn", "ica", "integrado"]:
        sdr_tpt = [l["sdr_trompete"] for l in linhas if l["pipeline"] == pipeline]
        sdr_vln = [l["sdr_violino"] for l in linhas if l["pipeline"] == pipeline]
        print(f"{pipeline:10s} | Trompete: {np.mean(sdr_tpt):6.2f} ± {np.std(sdr_tpt):5.2f} dB "
              f"| Violino: {np.mean(sdr_vln):6.2f} ± {np.std(sdr_vln):5.2f} dB "
              f"| n={len(sdr_tpt)}")

if __name__ == "__main__":
    # Deixe None para rodar em todas as amostras do dataset_final, ou defina um número para um teste rápido.
    rodar_lote(n_amostras=None)
