from treino import treinar_modelo

if __name__ == "__main__":
    # Mesmo treino em dados pós-ICA (dataset_pos_ica), agora com a loss SA-SDR + PIT.
    # Checkpoint separado do modelo_bss_pos_ica.pth (MSE) para comparação A/B.
    treinar_modelo(
        folder_path=r".\dataset_pos_ica",
        caminho_modelo="modelos/modelo_bss_pos_ica_sasdr.pth",
        caminho_log="historicos_de_treinamento/historico_treinamento_pos_ica_sasdr.txt",
        num_epocas=40,
    )
