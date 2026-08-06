from treino import treinar_modelo, ModeloBSS_Profundo

if __name__ == "__main__":
    # Mesma receita que funcionou bem (SA-SDR + PIT, dados crus), agora com um bloco a mais
    # de dilatacao (ModeloBSS_Profundo) para testar se mais campo receptivo temporal ajuda.
    # Checkpoint separado -- nao mexe no modelo_bss_hibrido_sasdr.pth que ja funciona.
    treinar_modelo(
        folder_path=r".\dataset_final",
        caminho_modelo="modelos/modelo_bss_hibrido_profundo.pth",
        caminho_log="historicos_de_treinamento/historico_treinamento_profundo.txt",
        num_epocas=40,
        usar_pit=True,
        classe_modelo=ModeloBSS_Profundo,
    )
