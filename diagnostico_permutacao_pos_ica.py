import os
from collections import Counter

import numpy as np
import soundfile as sf

# Reaproveita a CNN e a avaliação (que já resolve a permutação via mir_eval) do integracaoDosMet.py
from integracaoDosMet import separar_com_cnn, avaliar_separacao

PASTA_POS_ICA = r".\dataset_pos_ica"
MODELO_POS_ICA = "modelos/modelo_bss_pos_ica_sasdr.pth"


def diagnosticar(n_amostras=None):
    arquivos = sorted(f for f in os.listdir(PASTA_POS_ICA) if f.startswith("mix_") and f.endswith(".wav"))
    ids = [f.replace("mix_", "").replace(".wav", "") for f in arquivos]
    if n_amostras is not None:
        ids = ids[:n_amostras]

    contagem_entrada = Counter()  # identidade real dos canais do ICA (canal_0/canal_1 vs trompete/violino)
    contagem_saida = Counter()    # qual ramo da CNN (A/B) a rede usou pra cada instrumento
    concordancia = 0
    total = 0

    # SDR da saída da CNN, separado por grupo: maioria (canal_0=Violino, o padrão comum)
    # vs minoria (canal_0=Trompete, o padrão raro/invertido)
    sdr_por_grupo = {"maioria": {"trompete": [], "violino": []}, "minoria": {"trompete": [], "violino": []}}

    for idx, id_str in enumerate(ids):
        caminho_mix = os.path.join(PASTA_POS_ICA, f"mix_{id_str}.wav")
        caminho_tpt = os.path.join(PASTA_POS_ICA, f"target_{id_str}_trompete.wav")
        caminho_vln = os.path.join(PASTA_POS_ICA, f"target_{id_str}_violino.wav")

        if not (os.path.exists(caminho_tpt) and os.path.exists(caminho_vln)):
            continue

        entrada, sr = sf.read(caminho_mix, dtype='float32')
        entrada = entrada.T  # [canais, amostras]
        canal_0, canal_1 = entrada[0], entrada[1]

        tpt_original, _ = sf.read(caminho_tpt, dtype='float32')
        vln_original, _ = sf.read(caminho_vln, dtype='float32')

        # 1. Identidade real da entrada: qual canal do ICA bate com qual instrumento
        _, _, _, perm_entrada = avaliar_separacao(
            [tpt_original, vln_original], [canal_0, canal_1],
            ["Trompete", "Violino"], ["canal_0", "canal_1"],
            verbose=False,
        )

        # 2. Saída da rede: qual ramo (A = mascaras[0:2], B = mascaras[2:4]) bate com qual instrumento
        tpt_est, vln_est = separar_com_cnn(entrada, sr, caminho_modelo=MODELO_POS_ICA)
        sdr_saida, _, _, perm_saida = avaliar_separacao(
            [tpt_original, vln_original], [tpt_est, vln_est],
            ["Trompete", "Violino"], ["ramo_A", "ramo_B"],
            verbose=False,
        )

        contagem_entrada[tuple(perm_entrada)] += 1
        contagem_saida[tuple(perm_saida)] += 1

        if perm_entrada[0] == perm_saida[0]:
            concordancia += 1
        total += 1

        # perm_entrada == (0, 1) -> canal_0 é Trompete -> padrão raro (minoria)
        # perm_entrada != (0, 1) -> canal_0 é Violino  -> padrão comum (maioria)
        grupo = "minoria" if tuple(perm_entrada) == (0, 1) else "maioria"
        sdr_por_grupo[grupo]["trompete"].append(sdr_saida[0])
        sdr_por_grupo[grupo]["violino"].append(sdr_saida[1])

        if (idx + 1) % 20 == 0 or (idx + 1) == len(ids):
            print(f"[{idx + 1}/{len(ids)}] processado.")

    def nome_perm(perm, rotulo_0, rotulo_1):
        return f"{rotulo_0}->Trompete,{rotulo_1}->Violino" if perm == (0, 1) else f"{rotulo_0}->Violino,{rotulo_1}->Trompete"

    print("\n=== Distribuição da permutação na ENTRADA (canais do ICA) ===")
    for perm, count in contagem_entrada.items():
        print(f"  {nome_perm(perm, 'canal_0', 'canal_1')}: {count}/{total} ({100 * count / total:.1f}%)")

    print("\n=== Distribuição da permutação na SAÍDA (ramos da CNN) ===")
    for perm, count in contagem_saida.items():
        print(f"  {nome_perm(perm, 'ramo_A', 'ramo_B')}: {count}/{total} ({100 * count / total:.1f}%)")

    print("\n=== Concordância entrada-saída ===")
    print(f"A rede manteve a mesma identidade física da entrada em {concordancia}/{total} ({100 * concordancia / total:.1f}%) das amostras")
    print("(~50% esperado se a rede ignora o conteúdo real e só segue um viés fixo por ramo;")
    print(" perto de 100% indicaria que ela realmente rastreia o conteúdo amostra a amostra)")

    print("\n=== SDR da CNN por grupo (maioria = padrão comum do ICA, minoria = padrão invertido) ===")
    for grupo in ("maioria", "minoria"):
        tpt_vals = sdr_por_grupo[grupo]["trompete"]
        vln_vals = sdr_por_grupo[grupo]["violino"]
        if not tpt_vals:
            print(f"  {grupo}: nenhuma amostra")
            continue
        print(f"  {grupo} (n={len(tpt_vals)}): "
              f"Trompete {np.mean(tpt_vals):6.2f} ± {np.std(tpt_vals):5.2f} dB | "
              f"Violino {np.mean(vln_vals):6.2f} ± {np.std(vln_vals):5.2f} dB")


if __name__ == "__main__":
    diagnosticar(n_amostras=None)
