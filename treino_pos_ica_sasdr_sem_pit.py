from treino import treinar_modelo

if __name__ == "__main__":
    # Mesmo treino pos-ICA com SA-SDR, mas com correspondência ramo->instrumento FIXA
    # (usar_pit=False) em vez de deixar o PIT escolher a permutação por amostra.
    # Testa a hipótese de que o PIT estava causando o colapso de um dos ramos.
    treinar_modelo(
        folder_path=r".\dataset_pos_ica",
        caminho_modelo="modelos/modelo_bss_pos_ica_sasdr_sem_pit.pth",
        caminho_log="historicos_de_treinamento/historico_treinamento_pos_ica_sasdr_sem_pit.txt",
        num_epocas=40,
        usar_pit=False,
    )
