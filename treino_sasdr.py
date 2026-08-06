from treino import treinar_modelo

if __name__ == "__main__":
    # Mesmo treino em dados crus (dataset_final), agora com a loss SA-SDR + PIT.
    # Checkpoint separado do modelo_bss_hibrido.pth (MSE) para comparação A/B.
    treinar_modelo(
        folder_path=r".\dataset_final",
        caminho_modelo="modelos/modelo_bss_hibrido_sasdr.pth",
        caminho_log="historicos_de_treinamento/historico_treinamento_sasdr.txt",
        num_epocas=40,
    )
