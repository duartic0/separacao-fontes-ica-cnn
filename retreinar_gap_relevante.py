import os
from treino import treinar_modelo, ModeloBSS_Hibrido, ModeloBSS_Residual, ModeloBSS_Profundo

# Retreina, com o bug de checkpoint corrigido (treino.py nao sobrescreve mais o melhor
# modelo com os pesos da ultima epoca), todos os experimentos cujo gap entre a epoca de
# melhor validacao e a epoca final era "pequeno" ou "relevante" (nao desprezivel).
# Ordem: comeca pelo mais rapido (smoke test do fix), depois o resultado principal
# (fase_crua), depois os demais por ordem de importancia no relatorio.
#
# Ficam de fora, de proposito:
# - CNN dados crus, MSE original (gap 0.0025, desprezivel)
# - CNN pos-ICA, MSE original (calcular_loss_batch nao tem mais nenhum caminho de MSE --
#   foi totalmente substituida por SA-SDR+PIT. Rechamar treinar_modelo() aqui nao "conserta"
#   o checkpoint do experimento MSE historico, roda SA-SDR+PIT por so 10 epocas (a config
#   antiga era pensada pra MSE) e produziria um resultado pior e mal rotulado como "MSE")
# - CNN pos-ICA, sem PIT (gap 0.0057, desprezivel; ja era um experimento refutado)
# - CNN pos-ICA, SA-SDR+PIT, ordem original do ICA (instavel por causa do dataset, nao
#   do checkpoint -- retreinar nao resolveria a instabilidade catastrofica documentada)

MARCADOR_DIR = "historicos_de_treinamento"

ETAPAS = [
    dict(
        nome="pos_ica_fase_crua",
        marcador=".done_pos_ica_fase_crua",
        kwargs=dict(
            folder_path=r".\dataset_pos_ica_ordenado",
            pasta_mix_referencia=r".\dataset_final",
            caminho_modelo="modelos/modelo_bss_pos_ica_fase_crua.pth",
            caminho_log="historicos_de_treinamento/historico_treinamento_pos_ica_fase_crua.txt",
            num_epocas=40,
            usar_pit=True,
            usar_fase_referencia=True,
            classe_modelo=ModeloBSS_Hibrido,
        ),
    ),
    dict(
        nome="cnn_sasdr_raso",
        marcador=".done_cnn_sasdr_raso",
        kwargs=dict(
            folder_path=r".\dataset_final",
            caminho_modelo="modelos/modelo_bss_hibrido_sasdr.pth",
            caminho_log="historicos_de_treinamento/historico_treinamento_sasdr.txt",
            num_epocas=40,
        ),
    ),
    dict(
        nome="pos_ica_sasdr_ordenado",
        marcador=".done_pos_ica_sasdr_ordenado",
        kwargs=dict(
            folder_path=r".\dataset_pos_ica_ordenado",
            caminho_modelo="modelos/modelo_bss_pos_ica_sasdr_ordenado.pth",
            caminho_log="historicos_de_treinamento/historico_treinamento_pos_ica_sasdr_ordenado.txt",
            num_epocas=40,
            usar_pit=True,
        ),
    ),
    dict(
        nome="cnn_sasdr_profundo",
        marcador=".done_cnn_sasdr_profundo",
        kwargs=dict(
            folder_path=r".\dataset_final",
            caminho_modelo="modelos/modelo_bss_hibrido_profundo.pth",
            caminho_log="historicos_de_treinamento/historico_treinamento_profundo.txt",
            num_epocas=40,
            usar_pit=True,
            classe_modelo=ModeloBSS_Profundo,
        ),
    ),
    dict(
        nome="pos_ica_residual",
        marcador=".done_pos_ica_residual",
        kwargs=dict(
            folder_path=r".\dataset_pos_ica_ordenado",
            caminho_modelo="modelos/modelo_bss_pos_ica_residual.pth",
            caminho_log="historicos_de_treinamento/historico_treinamento_pos_ica_residual.txt",
            num_epocas=40,
            usar_pit=True,
            classe_modelo=ModeloBSS_Residual,
        ),
    ),
]

if __name__ == "__main__":
    for etapa in ETAPAS:
        caminho_marcador = os.path.join(MARCADOR_DIR, etapa["marcador"])
        if os.path.exists(caminho_marcador):
            print(f"[{etapa['nome']}] ja concluido nesta bateria, pulando.")
            continue
        print(f"\n{'=' * 70}\nIniciando etapa: {etapa['nome']}\n{'=' * 70}\n")
        treinar_modelo(**etapa["kwargs"])
        with open(caminho_marcador, "w") as f:
            f.write("ok\n")
        print(f"[{etapa['nome']}] concluido e marcado.")

    print("\nBateria completa! Todos os experimentos com gap nao-desprezivel foram retreinados.")
