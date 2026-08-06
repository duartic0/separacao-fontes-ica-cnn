from treino import treinar_modelo, ModeloBSS_Hibrido

if __name__ == "__main__":
    # Testa a hipotese propria (fase da mistura crua original em vez da fase da
    # propria saida do ICA na reconstrucao por ISTFT). Usa a arquitetura ORIGINAL
    # (sem residual), de proposito, pra isolar so a variavel "fase" -- a Etapa 1
    # (residual) ja foi testada isoladamente e nao resolveu o problema.
    treinar_modelo(
        folder_path=r".\dataset_pos_ica_ordenado",
        pasta_mix_referencia=r".\dataset_final",
        caminho_modelo="modelos/modelo_bss_pos_ica_fase_crua.pth",
        caminho_log="historicos_de_treinamento/historico_treinamento_pos_ica_fase_crua.txt",
        num_epocas=40,
        usar_pit=True,
        usar_fase_referencia=True,
        classe_modelo=ModeloBSS_Hibrido,
    )
