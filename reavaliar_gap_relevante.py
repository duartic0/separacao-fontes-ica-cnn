from avaliar_pos_ica_lote import rodar_lote_pos_ica
from treino import ModeloBSS_Hibrido, ModeloBSS_Residual, ModeloBSS_Profundo

if __name__ == "__main__":
    print("=== CNN pos-ICA, fase da mistura crua ===")
    rodar_lote_pos_ica(
        pasta=r".\dataset_pos_ica_ordenado",
        caminho_modelo="modelos/modelo_bss_pos_ica_fase_crua.pth",
        arquivo_saida="resultados/resultados_pos_ica_fase_crua.csv",
        nome_pipeline="pos_ica_fase_crua",
        classe_modelo=ModeloBSS_Hibrido,
        pasta_fase_referencia=r".\dataset_final",
    )

    print("\n=== CNN (dados crus), SA-SDR+PIT, raso ===")
    rodar_lote_pos_ica(
        pasta=r".\dataset_final",
        caminho_modelo="modelos/modelo_bss_hibrido_sasdr.pth",
        arquivo_saida="resultados/resultados_cnn_sasdr.csv",
        nome_pipeline="cnn_sasdr",
    )

    print("\n=== CNN pos-ICA, SA-SDR+PIT, dataset reordenado ===")
    rodar_lote_pos_ica(
        pasta=r".\dataset_pos_ica_ordenado",
        caminho_modelo="modelos/modelo_bss_pos_ica_sasdr_ordenado.pth",
        arquivo_saida="resultados/resultados_pos_ica_sasdr_ordenado.csv",
        nome_pipeline="pos_ica_sasdr_ordenado",
    )

    print("\n=== CNN (dados crus), SA-SDR+PIT, profundo (5 blocos) ===")
    rodar_lote_pos_ica(
        pasta=r".\dataset_final",
        caminho_modelo="modelos/modelo_bss_hibrido_profundo.pth",
        arquivo_saida="resultados/resultados_cnn_profundo.csv",
        nome_pipeline="cnn_profundo",
        classe_modelo=ModeloBSS_Profundo,
    )

    print("\n=== CNN pos-ICA, SA-SDR+PIT, residual ===")
    rodar_lote_pos_ica(
        pasta=r".\dataset_pos_ica_ordenado",
        caminho_modelo="modelos/modelo_bss_pos_ica_residual.pth",
        arquivo_saida="resultados/resultados_pos_ica_residual.csv",
        nome_pipeline="pos_ica_residual",
        classe_modelo=ModeloBSS_Residual,
    )

    print("\nReavaliacao completa!")
