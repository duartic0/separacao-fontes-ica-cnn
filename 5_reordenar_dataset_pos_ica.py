import os
import shutil

import soundfile as sf

# Reaproveita a avaliacao (mir_eval) do integracaoDosMet.py -- mesma logica ja usada
# no diagnostico de permutacao, so que agora pra REORDENAR o dataset em vez de medir.
from integracaoDosMet import avaliar_separacao

PASTA_ORIGEM = r".\dataset_pos_ica"
PASTA_DESTINO = r".\dataset_pos_ica_ordenado"


def gerar_dataset_ordenado():
    if not os.path.exists(PASTA_DESTINO):
        os.makedirs(PASTA_DESTINO)

    arquivos = sorted(f for f in os.listdir(PASTA_ORIGEM) if f.startswith("mix_") and f.endswith(".wav"))
    ids = [f.replace("mix_", "").replace(".wav", "") for f in arquivos]

    print(f"Reordenando {len(ids)} amostras (canal_0=Trompete, canal_1=Violino sempre)...")

    trocados = 0
    processados = 0
    for idx, id_str in enumerate(ids):
        caminho_mix = os.path.join(PASTA_ORIGEM, f"mix_{id_str}.wav")
        caminho_tpt = os.path.join(PASTA_ORIGEM, f"target_{id_str}_trompete.wav")
        caminho_vln = os.path.join(PASTA_ORIGEM, f"target_{id_str}_violino.wav")

        if not (os.path.exists(caminho_tpt) and os.path.exists(caminho_vln)):
            print(f"[{id_str}] Aviso: targets não encontrados, pulando.")
            continue

        entrada, sr = sf.read(caminho_mix, dtype='float32')
        entrada = entrada.T  # [canais, amostras]
        canal_0, canal_1 = entrada[0], entrada[1]

        tpt_original, _ = sf.read(caminho_tpt, dtype='float32')
        vln_original, _ = sf.read(caminho_vln, dtype='float32')

        _, _, _, perm = avaliar_separacao(
            [tpt_original, vln_original], [canal_0, canal_1],
            ["Trompete", "Violino"], ["canal_0", "canal_1"],
            verbose=False,
        )

        if perm[0] == 0:
            saida = entrada  # já está canal_0=Trompete, canal_1=Violino
        else:
            saida = entrada[::-1]  # troca os canais
            trocados += 1

        sf.write(os.path.join(PASTA_DESTINO, f"mix_{id_str}.wav"), saida.T, sr)
        shutil.copy2(caminho_tpt, os.path.join(PASTA_DESTINO, f"target_{id_str}_trompete.wav"))
        shutil.copy2(caminho_vln, os.path.join(PASTA_DESTINO, f"target_{id_str}_violino.wav"))

        processados += 1
        if processados % 40 == 0 or (idx + 1) == len(ids):
            print(f"[{processados}/{len(ids)}] processado.")

    print(f"\nPronto. {trocados}/{processados} amostras precisaram trocar de canal.")
    print(f"Dataset reordenado salvo em '{PASTA_DESTINO}'.")


if __name__ == "__main__":
    gerar_dataset_ordenado()
