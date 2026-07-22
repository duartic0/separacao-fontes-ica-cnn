import os
import shutil
import numpy as np
import librosa
import soundfile as sf

# Reaproveita a matemática do ICA já usada em ICA.py / integracaoDosMet.py
from integracaoDosMet import center, whiten, fastIca

PASTA_ORIGEM = r".\dataset_final"
PASTA_DESTINO = r".\dataset_pos_ica"

def gerar_dataset_pos_ica():
    if not os.path.exists(PASTA_DESTINO):
        os.makedirs(PASTA_DESTINO)

    arquivos = sorted(f for f in os.listdir(PASTA_ORIGEM) if f.startswith("mix_") and f.endswith(".wav"))
    ids = [f.replace("mix_", "").replace(".wav", "") for f in arquivos]

    print(f"Gerando dataset pós-ICA para {len(ids)} amostras em '{PASTA_DESTINO}'...")

    for idx, id_str in enumerate(ids):
        caminho_mistura = os.path.join(PASTA_ORIGEM, f"mix_{id_str}.wav")
        caminho_tpt = os.path.join(PASTA_ORIGEM, f"target_{id_str}_trompete.wav")
        caminho_vln = os.path.join(PASTA_ORIGEM, f"target_{id_str}_violino.wav")

        if not (os.path.exists(caminho_tpt) and os.path.exists(caminho_vln)):
            print(f"[{id_str}] Aviso: targets não encontrados, pulando.")
            continue

        print(f"[{idx + 1}/{len(ids)}] Rodando ICA na amostra {id_str}...")

        X, sr = librosa.load(caminho_mistura, sr=None, mono=False)
        Xc, _ = center(X)
        Xw, _ = whiten(Xc)
        W = fastIca(Xw, alpha=1)
        unMixed = Xw.T.dot(W.T).T

        # Ordem bruta/aleatória do ICA: NÃO usamos o ground truth para reordenar os canais.
        # A rede que for treinada nesse dataset precisa aprender a lidar com essa ambiguidade sozinha.
        fonte_1 = unMixed[0, :]
        fonte_2 = unMixed[1, :]
        fonte_1 = fonte_1 / np.max(np.abs(fonte_1))
        fonte_2 = fonte_2 / np.max(np.abs(fonte_2))

        mix_pos_ica = np.stack([fonte_1, fonte_2]).T  # [amostras, canais] para sf.write
        sf.write(os.path.join(PASTA_DESTINO, f"mix_{id_str}.wav"), mix_pos_ica, sr)

        # Os targets (ground truth) não mudam -- só copiamos para a nova pasta
        shutil.copy2(caminho_tpt, os.path.join(PASTA_DESTINO, f"target_{id_str}_trompete.wav"))
        shutil.copy2(caminho_vln, os.path.join(PASTA_DESTINO, f"target_{id_str}_violino.wav"))

    print(f"\nDataset pós-ICA pronto em '{PASTA_DESTINO}'.")
    print("Pode treinar apontando dataset.py/treino.py para essa pasta no lugar de 'dataset_final'.")

if __name__ == "__main__":
    gerar_dataset_pos_ica()
