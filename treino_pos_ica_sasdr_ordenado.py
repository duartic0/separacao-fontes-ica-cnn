from treino import treinar_modelo

if __name__ == "__main__":
    # Treino pos-ICA com SA-SDR, agora no dataset reordenado (canal_0=Trompete,
    # canal_1=Violino sempre). Com a entrada consistente, o PIT deixa de ser
    # estritamente necessario (nao ha mais ambiguidade real), mas mantemos usar_pit=True
    # como rede de seguranca -- nao deve fazer diferenca se a reordenacao funcionou.
    treinar_modelo(
        folder_path=r".\dataset_pos_ica_ordenado",
        caminho_modelo="modelos/modelo_bss_pos_ica_sasdr_ordenado.pth",
        caminho_log="historicos_de_treinamento/historico_treinamento_pos_ica_sasdr_ordenado.txt",
        num_epocas=40,
        usar_pit=True,
    )
