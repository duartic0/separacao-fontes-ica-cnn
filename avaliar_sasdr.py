from avaliar_pos_ica_lote import rodar_lote_pos_ica

if __name__ == "__main__":
    print("=== CNN (dados crus) treinada com SA-SDR + PIT ===")
    rodar_lote_pos_ica(
        pasta=r".\dataset_final",
        caminho_modelo="modelos/modelo_bss_hibrido_sasdr.pth",
        arquivo_saida="resultados/resultados_cnn_sasdr.csv",
        nome_pipeline="cnn_sasdr",
    )

    print("\n=== CNN pós-ICA treinada com SA-SDR + PIT ===")
    rodar_lote_pos_ica(
        pasta=r".\dataset_pos_ica",
        caminho_modelo="modelos/modelo_bss_pos_ica_sasdr.pth",
        arquivo_saida="resultados/resultados_pos_ica_sasdr.csv",
        nome_pipeline="pos_ica_sasdr",
    )
