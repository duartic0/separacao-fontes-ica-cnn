from treino import treinar_modelo

if __name__ == "__main__":
    # Mesmo treino de sempre (treino.py), só que apontado pro dataset pós-ICA
    # e salvando em arquivos separados pra não sobrescrever o modelo original.
    treinar_modelo(
        folder_path=r".\dataset_pos_ica",
        caminho_modelo="modelos/modelo_bss_pos_ica.pth",
        caminho_log="historicos_de_treinamento/historico_treinamento_pos_ica.txt",
    )
