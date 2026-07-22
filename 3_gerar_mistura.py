import os
import numpy as np
import soundfile as sf
import json

# Configurações de pastas
PASTA_WAV = r".\audios_isolados"
PASTA_MIX = r".\dataset_final"

if not os.path.exists(PASTA_MIX):
    os.makedirs(PASTA_MIX)

def realizar_mistura_dinamica():
    # Pega os IDs únicos olhando para os arquivos gerados
    arquivos = [f for f in os.listdir(PASTA_WAV) if f.endswith('.wav')]
    amostras = sorted(list(set([f.split('_')[1] for f in arquivos])))
    
    registro_matrizes = {}
    print(f"Preparando {len(amostras)} pares matematicamente perfeitos para BSS...")

    for id_str in amostras:
        f_tpt = os.path.join(PASTA_WAV, f"amostra_{id_str}_trompete.wav")
        f_vln = os.path.join(PASTA_WAV, f"amostra_{id_str}_violino.wav")

        if not os.path.exists(f_tpt) or not os.path.exists(f_vln):
            print(f"Aviso: Par {id_str} incompleto. Pulando...")
            continue

        s_tpt, sr = sf.read(f_tpt)
        s_vln, _ = sf.read(f_vln)

        # 1. Garantir que sejam sinais Mono
        # O MuseScore costuma exportar estéreo. Pegamos a média dos canais.
        if s_tpt.ndim > 1: s_tpt = np.mean(s_tpt, axis=1)
        if s_vln.ndim > 1: s_vln = np.mean(s_vln, axis=1)

        # 2. Alinhamento por Zero-Padding (Preenchimento com zeros)
        max_len = max(len(s_tpt), len(s_vln))
        s_tpt_padded = np.pad(s_tpt, (0, max_len - len(s_tpt)), 'constant')
        s_vln_padded = np.pad(s_vln, (0, max_len - len(s_vln)), 'constant')

        # 3. Gerar Matriz de Mistura (a, b entre 0.5 e 0.8)
        a = np.random.uniform(0.5, 0.8)
        b = np.random.uniform(0.5, 0.8)
        A = np.array([[a, 1-a], 
                      [1-b, b]])
        
        # Guardar matriz para o log
        registro_matrizes[id_str] = A.tolist()

        # 4. Mistura Matricial
        fontes = np.vstack([s_tpt_padded, s_vln_padded])
        mistura = A @ fontes # [2 canais x Amostras]

        # 5. Normalização Global de Amplitude
        max_amp = np.max(np.abs(mistura))
        fator_norm = 0.89 / max_amp if max_amp > 0 else 1.0
        
        mistura_final = mistura * fator_norm
        
        # É VITAL aplicar o mesmo fator nas fontes originais para que A * S = X continue válido!
        s_tpt_final = s_tpt_padded * fator_norm
        s_vln_final = s_vln_padded * fator_norm

        # 6. Salvar os arquivos no Dataset Final
        # Salva a mistura estéreo (Entrada da rede)
        sf.write(os.path.join(PASTA_MIX, f"mix_{id_str}.wav"), mistura_final.T, sr)
        
        # Salva as fontes isoladas mono e alinhadas (Ground Truth / Alvo da rede)
        sf.write(os.path.join(PASTA_MIX, f"target_{id_str}_trompete.wav"), s_tpt_final, sr)
        sf.write(os.path.join(PASTA_MIX, f"target_{id_str}_violino.wav"), s_vln_final, sr)

    # 7. Exportar o log de matrizes
    with open(os.path.join(PASTA_MIX, 'log_matrizes.json'), 'w') as f:
        json.dump(registro_matrizes, f, indent=4)

    print("\nProcesso finalizado! A pasta 'dataset_final' agora contém Entradas e Alvos prontos.")

if __name__ == "__main__":
    realizar_mistura_dinamica()