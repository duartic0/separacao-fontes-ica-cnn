from treino import treinar_modelo, ModeloBSS_Residual

if __name__ == "__main__":
    # Testa a sugestao dos professores (conexoes residuais) isolada -- mesma receita
    # que ja funciona no pos-ICA (SA-SDR + PIT, dataset reordenado), so trocando a
    # arquitetura por uma versao com atalhos residuais em cada bloco.
    treinar_modelo(
        folder_path=r".\dataset_pos_ica_ordenado",
        caminho_modelo="modelos/modelo_bss_pos_ica_residual.pth",
        caminho_log="historicos_de_treinamento/historico_treinamento_pos_ica_residual.txt",
        num_epocas=40,
        usar_pit=True,
        classe_modelo=ModeloBSS_Residual,
    )
