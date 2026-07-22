#criar uma pasta IC_Dataset, dentro dessa pasta criar as subpastas partituras_xml e audios_isolados 

import os
import random
from music21 import stream, note, duration, scale, instrument, tempo, key

# Configurações
# --- CONFIGURAÇÃO DO LOTE ---
QUANTIDADE = 50  # Quantos arquivos gerar NESTA rodada
OFFSET = 150      # Mude para 50 na segunda rodada, 100 na terceira, etc.
PASTA_XML = r".\partituras_xml"
if not os.path.exists(PASTA_XML): os.makedirs(PASTA_XML)

def criar_par_sincronizado(id_amostra):
    tonalidade = random.choice(['C', 'G', 'D', 'F', 'Bb']) # Tons comuns para trompete/violino
    escala = scale.MajorScale(tonalidade)
    bpm_sorteado = random.choice([80, 90, 100, 110, 120, 130, 140, 150])
    
    # Criamos os dois instrumentos no mesmo "Score" para garantir sincronia
    score = stream.Score()
    
    # Configurações de cada parte
    dados_inst = [
        {'nome': 'trompete', 'inst': instrument.Trumpet(), 'oitavas': (4, 5)},
        {'nome': 'violino', 'inst': instrument.Violin(), 'oitavas': (4, 6)}
    ]

    for info in dados_inst:
        parte = stream.Part()
        parte.insert(0, info['inst'])

        # Adiciona a armadura de clave corretamente
        parte.insert(0, key.Key(tonalidade))

        # Adiciona a marcação de tempo sorteada
        parte.insert(0, tempo.MetronomeMark(number=bpm_sorteado))
        
        
        notas_escala = escala.getPitches(f"C{info['oitavas'][0]}", f"C{info['oitavas'][1]}")
        
        tempo_acumulado = 0
        while tempo_acumulado < 40: # 40 tempos (ex: 10 compassos 4/4)
            dur = random.choice([0.5, 1.0, 2.0])
            if tempo_acumulado + dur > 40: dur = 40 - tempo_acumulado
            
            n = note.Note(random.choice(notas_escala))
            n.duration = duration.Duration(dur)
            parte.append(n)
            tempo_acumulado += dur
        
        # Salva cada instrumento em seu próprio arquivo XML para o MuseScore processar isolado
        nome_arquivo = f"amostra_{id_amostra}_{info['nome']}.musicxml"
        parte.write('musicxml', fp=os.path.join(PASTA_XML, nome_arquivo))

for i in range(OFFSET, OFFSET + QUANTIDADE):
    id_str = str(i).zfill(3)
    criar_par_sincronizado(id_str)
    print(f"Par {id_str} gerado em {PASTA_XML}")