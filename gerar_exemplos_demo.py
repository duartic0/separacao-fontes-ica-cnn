import os
import shutil
import numpy as np
import soundfile as sf

from integracaoDosMet import separar_com_ica, separar_com_cnn, avaliar_separacao
from treino import ModeloBSS_Hibrido, ModeloBSS_Profundo

# Amostra escolhida por ser a mais representativa: e' a que fica mais proxima da
# media geral de SDR em TODOS os pipelines da tabela (ICA, CNN MSE, CNN SA-SDR+PIT
# profundo, CNN pos-ICA fase da mistura crua), tanto pro trompete quanto pro violino --
# nao e' nem o melhor nem o pior caso de nenhum metodo, so um exemplo tipico.
ID = "056"

PASTA_SAIDA = "exemplos_demo"
os.makedirs(PASTA_SAIDA, exist_ok=True)


def salvar(nome, wave, sr):
    caminho = os.path.join(PASTA_SAIDA, nome)
    sf.write(caminho, wave, sr)
    print(f"salvo: {caminho}")


def identificar_e_salvar(prefixo, saida_A, saida_B, tpt_original, vln_original, sr):
    """Usa a resolucao de permutacao do mir_eval pra saber qual saida (A ou B)
    corresponde a qual instrumento, e salva com o nome certo."""
    _, _, _, perm = avaliar_separacao(
        [tpt_original, vln_original], [saida_A, saida_B],
        ["trompete", "violino"], ["A", "B"], verbose=False,
    )
    saidas = [saida_A, saida_B]
    salvar(f"{prefixo}_trompete.wav", saidas[perm[0]], sr)
    salvar(f"{prefixo}_violino.wav", saidas[perm[1]], sr)


def principal():
    caminho_mix = f"dataset_final/mix_{ID}.wav"
    caminho_tpt_original = f"dataset_final/target_{ID}_trompete.wav"
    caminho_vln_original = f"dataset_final/target_{ID}_violino.wav"
    caminho_mix_pos_ica = f"dataset_pos_ica_ordenado/mix_{ID}.wav"

    tpt_original, sr = sf.read(caminho_tpt_original, dtype='float32')
    vln_original, _ = sf.read(caminho_vln_original, dtype='float32')

    # 0. Mistura original e instrumentos originais (referencia)
    shutil.copy(caminho_mix, os.path.join(PASTA_SAIDA, "00_mistura_original.wav"))
    print(f"salvo: {PASTA_SAIDA}/00_mistura_original.wav")
    shutil.copy(caminho_tpt_original, os.path.join(PASTA_SAIDA, "01_trompete_original.wav"))
    print(f"salvo: {PASTA_SAIDA}/01_trompete_original.wav")
    shutil.copy(caminho_vln_original, os.path.join(PASTA_SAIDA, "02_violino_original.wav"))
    print(f"salvo: {PASTA_SAIDA}/02_violino_original.wav")

    # 1. ICA sozinho
    fonte_1, fonte_2, sr_ica = separar_com_ica(caminho_mix)
    identificar_e_salvar("03_ica_sozinho", fonte_1, fonte_2, tpt_original, vln_original, sr_ica)

    # 2. CNN (dados crus), MSE
    mix_np, _ = sf.read(caminho_mix, dtype='float32')
    mix_np = mix_np.T  # [canais, amostras]
    tpt_mse, vln_mse = separar_com_cnn(
        mix_np, sr, caminho_modelo="modelos/modelo_bss_hibrido.pth", classe_modelo=ModeloBSS_Hibrido,
    )
    identificar_e_salvar("04_cnn_mse", tpt_mse, vln_mse, tpt_original, vln_original, sr)

    # 3. CNN (dados crus), SA-SDR+PIT (arquitetura profunda, 5 blocos)
    tpt_sasdr, vln_sasdr = separar_com_cnn(
        mix_np, sr, caminho_modelo="modelos/modelo_bss_hibrido_profundo.pth", classe_modelo=ModeloBSS_Profundo,
    )
    identificar_e_salvar("05_cnn_sasdr_pit", tpt_sasdr, vln_sasdr, tpt_original, vln_original, sr)

    # 4. CNN pos-ICA, fase da mistura crua -- usa a saida do ICA JA' PRE-CALCULADA e
    # reordenada (dataset_pos_ica_ordenado), nao uma nova chamada do FastICA (que tem
    # inicializacao aleatoria) -- assim o exemplo bate exatamente com o que o modelo
    # viu no treino/avaliacao reportados na tabela.
    mix_pos_ica_np, _ = sf.read(caminho_mix_pos_ica, dtype='float32')
    mix_pos_ica_np = mix_pos_ica_np.T
    tpt_fase_crua, vln_fase_crua = separar_com_cnn(
        mix_pos_ica_np, sr, caminho_modelo="modelos/modelo_bss_pos_ica_fase_crua.pth",
        classe_modelo=ModeloBSS_Hibrido, entrada_fase_referencia_np=mix_np,
    )
    identificar_e_salvar("06_cnn_pos_ica_fase_crua", tpt_fase_crua, vln_fase_crua, tpt_original, vln_original, sr)

    print(f"\nTodos os exemplos da amostra {ID} salvos em '{PASTA_SAIDA}/'.")


if __name__ == "__main__":
    principal()
