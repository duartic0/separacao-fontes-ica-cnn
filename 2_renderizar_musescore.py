import os
import json
import subprocess

MSCORE_EXE = r"C:\Program Files\MuseScore 4\bin\MuseScore4.exe"
PASTA_XML = r".\partituras_xml"
PASTA_MSCZ = r".\partituras_mscz"
PASTA_WAV = r".\audios_isolados"

for p in [PASTA_MSCZ, PASTA_WAV]:
    if not os.path.exists(p): os.makedirs(p)

def processar():
    arquivos_xml = [f for f in os.listdir(PASTA_XML) if f.endswith('.musicxml')]
    
    # 1. Primeiro transformamos XML em MSCZ (para sua biblioteca de partituras)
    for xml in arquivos_xml:
        nome = os.path.splitext(xml)[0]
        saida_mscz = os.path.join(PASTA_MSCZ, f"{nome}.mscz")
        subprocess.run([MSCORE_EXE, "-o", saida_mscz, os.path.join(PASTA_XML, xml)], shell=True)

    # 2. Agora geramos os áudios via job queue (mais rápido)
    jobs = []
    for mscz in os.listdir(PASTA_MSCZ):
        nome = os.path.splitext(mscz)[0]
        jobs.append({
            "in": os.path.abspath(os.path.join(PASTA_MSCZ, mscz)),
            "out": os.path.abspath(os.path.join(PASTA_WAV, f"{nome}.wav"))
        })
    
    with open('jobs.json', 'w') as f: json.dump(jobs, f)
    subprocess.run([MSCORE_EXE, "-j", "jobs.json"], shell=True)
    print("Processo concluído: MSCZ e WAV gerados.")

if __name__ == "__main__": processar()