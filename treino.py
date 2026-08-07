import torch
import torch.nn as nn
import torch.optim as optim
import torchaudio
from torch.utils.data import DataLoader, random_split # Adicionamos random_split
from tqdm import tqdm
import os

# Importando suas classes (mantenha como estava)
from dataset import IC_BSS_Dataset

# ==============================================================================
# AS CLASSES DA REDE (Mantidas intactas, pois a arquitetura não muda)
# ==============================================================================
class BlocoTCNHibrido(nn.Module):
    def __init__(self, canais_in, canais_out, dilatacao_tempo, dropout_p=0.3):
        super(BlocoTCNHibrido, self).__init__()
        self.conv = nn.Conv2d(canais_in, canais_out, kernel_size=(3, 3), 
                              padding=(1, dilatacao_tempo), dilation=(1, dilatacao_tempo))
        self.bn = nn.BatchNorm2d(canais_out)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout2d(p=dropout_p)
        self._inicializar_pesos()

    def _inicializar_pesos(self):
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        if self.conv.bias is not None:
            nn.init.constant_(self.conv.bias, 0)

    def forward(self, x):
        return self.dropout(self.relu(self.bn(self.conv(x))))

class ModeloBSS_Hibrido(nn.Module):
    def __init__(self):
        super(ModeloBSS_Hibrido, self).__init__()
        self.camada1 = BlocoTCNHibrido(canais_in=2,  canais_out=32, dilatacao_tempo=1)
        self.camada2 = BlocoTCNHibrido(canais_in=32, canais_out=64, dilatacao_tempo=2)
        self.camada3 = BlocoTCNHibrido(canais_in=64, canais_out=64, dilatacao_tempo=4)
        self.camada4 = BlocoTCNHibrido(canais_in=64, canais_out=32, dilatacao_tempo=8)
        self.conv_saida = nn.Conv2d(32, 4, kernel_size=1)
        
        nn.init.xavier_uniform_(self.conv_saida.weight)
        if self.conv_saida.bias is not None:
            nn.init.constant_(self.conv_saida.bias, 0)
            
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.camada1(x)
        x = self.camada2(x)
        x = self.camada3(x)
        x = self.camada4(x)
        return self.sigmoid(self.conv_saida(x))

class ModeloBSS_Profundo(nn.Module):
    """Mesma ideia do ModeloBSS_Hibrido, com um bloco a mais (dilatação 16) mantendo
    64 canais por mais tempo -- amplia o campo receptivo temporal sem alargar a rede."""
    def __init__(self):
        super(ModeloBSS_Profundo, self).__init__()
        self.camada1 = BlocoTCNHibrido(canais_in=2,  canais_out=32, dilatacao_tempo=1)
        self.camada2 = BlocoTCNHibrido(canais_in=32, canais_out=64, dilatacao_tempo=2)
        self.camada3 = BlocoTCNHibrido(canais_in=64, canais_out=64, dilatacao_tempo=4)
        self.camada4 = BlocoTCNHibrido(canais_in=64, canais_out=64, dilatacao_tempo=8)
        self.camada5 = BlocoTCNHibrido(canais_in=64, canais_out=32, dilatacao_tempo=16)
        self.conv_saida = nn.Conv2d(32, 4, kernel_size=1)

        nn.init.xavier_uniform_(self.conv_saida.weight)
        if self.conv_saida.bias is not None:
            nn.init.constant_(self.conv_saida.bias, 0)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.camada1(x)
        x = self.camada2(x)
        x = self.camada3(x)
        x = self.camada4(x)
        x = self.camada5(x)
        return self.sigmoid(self.conv_saida(x))

class BlocoTCNResidual(nn.Module):
    """Mesmo bloco do BlocoTCNHibrido, com um atalho residual (He et al. 2016): soma a
    entrada à saída da convolução. Quando os canais de entrada/saída diferem, o atalho
    passa por uma convolução 1x1 de projeção (o jeito padrão do ResNet de lidar com
    blocos que mudam de dimensão) em vez de identidade pura."""
    def __init__(self, canais_in, canais_out, dilatacao_tempo, dropout_p=0.3):
        super(BlocoTCNResidual, self).__init__()
        self.conv = nn.Conv2d(canais_in, canais_out, kernel_size=(3, 3),
                              padding=(1, dilatacao_tempo), dilation=(1, dilatacao_tempo))
        self.bn = nn.BatchNorm2d(canais_out)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout2d(p=dropout_p)
        if canais_in != canais_out:
            self.atalho = nn.Conv2d(canais_in, canais_out, kernel_size=1)
        else:
            self.atalho = nn.Identity()
        self._inicializar_pesos()

    def _inicializar_pesos(self):
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')
        if self.conv.bias is not None:
            nn.init.constant_(self.conv.bias, 0)

    def forward(self, x):
        saida = self.dropout(self.relu(self.bn(self.conv(x))))
        return saida + self.atalho(x)

class ModeloBSS_Residual(nn.Module):
    """Mesma estrutura do ModeloBSS_Hibrido (4 blocos, mesma progressão de canais e
    dilatações), trocando BlocoTCNHibrido por BlocoTCNResidual -- testa a sugestão dos
    professores (conexões residuais) isolada de qualquer outra mudança."""
    def __init__(self):
        super(ModeloBSS_Residual, self).__init__()
        self.camada1 = BlocoTCNResidual(canais_in=2,  canais_out=32, dilatacao_tempo=1)
        self.camada2 = BlocoTCNResidual(canais_in=32, canais_out=64, dilatacao_tempo=2)
        self.camada3 = BlocoTCNResidual(canais_in=64, canais_out=64, dilatacao_tempo=4)
        self.camada4 = BlocoTCNResidual(canais_in=64, canais_out=32, dilatacao_tempo=8)
        self.conv_saida = nn.Conv2d(32, 4, kernel_size=1)

        nn.init.xavier_uniform_(self.conv_saida.weight)
        if self.conv_saida.bias is not None:
            nn.init.constant_(self.conv_saida.bias, 0)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.camada1(x)
        x = self.camada2(x)
        x = self.camada3(x)
        x = self.camada4(x)
        return self.sigmoid(self.conv_saida(x))

# ==============================================================================
# O NOVO MOTOR DE TREINAMENTO (Com Splits, Validação e Teste)
# ==============================================================================
def calcular_sa_sdr(ref1, est1, ref2, est2, eps=1e-8):
    """SA-SDR (Eq. 9, von Neumann et al. 2021): soma as energias dos dois
    instrumentos ANTES do log, em vez de tirar a média de dois SDRs separados.
    Retorna um tensor [batch] (maior é melhor)."""
    energia_ref = (ref1 ** 2).sum(dim=(1, 2)) + (ref2 ** 2).sum(dim=(1, 2))
    energia_erro = ((ref1 - est1) ** 2).sum(dim=(1, 2)) + ((ref2 - est2) ** 2).sum(dim=(1, 2))
    return 10 * torch.log10((energia_ref + eps) / (energia_erro + eps))

def calcular_loss_batch(batch, modelo, istft, device, usar_pit=True, usar_fase_referencia=False):
    """Loss SA-SDR, calculado no domínio do tempo.

    A rede produz 2 estimativas (A e B) a partir das 4 máscaras. Com usar_pit=True,
    a correspondência com trompete/violino não é fixa: tentamos as duas permutações
    possíveis e usamos a que dá o maior SA-SDR (PIT). Com usar_pit=False, a
    correspondência é fixa (ramo_A->trompete, ramo_B->violino).

    usar_fase_referencia=True usa batch['mix_phase_referencia'] (a fase da mistura crua
    original, exposta pelo dataset via pasta_mix_referencia) em vez de batch['mix_phase']
    (a fase da própria entrada, que no pipeline pós-ICA já foi alterada pela separação).
    """
    mix_mag = batch['mix_mag'].to(device)
    mix_phase = batch['mix_phase_referencia' if usar_fase_referencia else 'mix_phase'].to(device)
    tpt_wave = batch['tpt_wave'].to(device)
    vln_wave = batch['vln_wave'].to(device)

    mascaras = modelo(mix_mag)

    mic_1 = mix_mag[:, 0:1, :, :]
    mic_2 = mix_mag[:, 1:2, :, :]

    est_A_log = (mascaras[:, 0:1, :, :] * mic_1) + (mascaras[:, 1:2, :, :] * mic_2)
    est_B_log = (mascaras[:, 2:3, :, :] * mic_1) + (mascaras[:, 3:4, :, :] * mic_2)

    # Desfaz a compressão log1p e reconstrói a forma de onda usando a fase da
    # mistura (ou da mistura crua de referência) como aproximação -- mesma abordagem
    # já usada na inferência (testar.py).
    fase_mix = mix_phase[:, 0:1, :, :]
    est_A_mag = torch.expm1(est_A_log) / 10.0
    est_B_mag = torch.expm1(est_B_log) / 10.0
    wave_A = istft(est_A_mag * torch.exp(1j * fase_mix))
    wave_B = istft(est_B_mag * torch.exp(1j * fase_mix))

    # ISTFT pode devolver algumas amostras a mais/menos que o alvo -- corta para o menor.
    tamanho_min = min(wave_A.shape[-1], wave_B.shape[-1], tpt_wave.shape[-1], vln_wave.shape[-1])
    wave_A = wave_A[..., :tamanho_min]
    wave_B = wave_B[..., :tamanho_min]
    tpt_wave = tpt_wave[..., :tamanho_min]
    vln_wave = vln_wave[..., :tamanho_min]

    # Correspondência fixa: ramo_A->trompete, ramo_B->violino.
    sdr_perm1 = calcular_sa_sdr(tpt_wave, wave_A, vln_wave, wave_B)

    if usar_pit:
        # PIT: tenta também a correspondência invertida e usa a melhor.
        sdr_perm2 = calcular_sa_sdr(tpt_wave, wave_B, vln_wave, wave_A)
        melhor_sdr = torch.maximum(sdr_perm1, sdr_perm2)
    else:
        melhor_sdr = sdr_perm1

    return -melhor_sdr.mean()

def treinar_modelo(folder_path=r".\dataset_final", caminho_modelo="modelos/modelo_bss_hibrido.pth", caminho_log="historicos_de_treinamento/historico_treinamento.txt", num_epocas=10, usar_pit=True, classe_modelo=ModeloBSS_Hibrido, pasta_mix_referencia=None, usar_fase_referencia=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}\n")

    # 1. Carregando e DIVIDINDO o Dataset
    print(f"Mapeando arquivos em '{folder_path}' e criando splits...")
    dataset_total = IC_BSS_Dataset(folder_path=folder_path, pasta_mix_referencia=pasta_mix_referencia)
    
    tamanho_total = len(dataset_total)
    tamanho_treino = int(0.8 * tamanho_total)
    tamanho_val = int(0.1 * tamanho_total)
    # O teste fica com o que sobrar para evitar erro de arredondamento
    tamanho_teste = tamanho_total - tamanho_treino - tamanho_val 

    # random_split faz a mágica de separar os índices sem mexer nos arquivos!
    # Seed fixa: garante o mesmo split se o treino precisar ser retomado depois de uma
    # interrupção (bateria, atualização do Windows, etc.) -- sem isso, retomar geraria um
    # split diferente do original e corromperia a comparação de "melhor época".
    ds_treino, ds_val, ds_teste = random_split(
        dataset_total, [tamanho_treino, tamanho_val, tamanho_teste],
        generator=torch.Generator().manual_seed(42)
    )

    print(f"Total de áudios: {tamanho_total}")
    print(f"Treino: {len(ds_treino)} | Validação: {len(ds_val)} | Teste: {len(ds_teste)}\n")

    # Criando os 3 DataLoaders (Apenas o treino é embaralhado)
    dl_treino = DataLoader(ds_treino, batch_size=4, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=4, shuffle=False)
    dl_teste = DataLoader(ds_teste, batch_size=4, shuffle=False)

    modelo = classe_modelo().to(device)
    istft = torchaudio.transforms.InverseSpectrogram(n_fft=2048, hop_length=512).to(device)
    optimizer = optim.Adam(modelo.parameters(), lr=0.001)

    # Variável para guardar os resultados e salvar no .txt depois
    log_resultados = [f"Resumo do Treinamento - Total Áudios: {tamanho_total}\n"]
    log_resultados.append("-" * 40 + "\n")

    melhor_loss_val = float('inf')
    epoca_inicial = 0

    # Retomada: se um treino anterior foi interrompido no meio (queda de energia,
    # atualização do Windows, etc.), continua da última época salva em vez de
    # começar do zero.
    caminho_checkpoint = os.path.splitext(caminho_modelo)[0] + "_retomada.pth"
    if os.path.exists(caminho_checkpoint):
        print(f"Encontrado checkpoint de retomada em '{caminho_checkpoint}' -- continuando o treino interrompido...")
        estado = torch.load(caminho_checkpoint, map_location=device, weights_only=False)
        modelo.load_state_dict(estado['modelo'])
        optimizer.load_state_dict(estado['optimizer'])
        epoca_inicial = estado['epoca'] + 1
        melhor_loss_val = estado['melhor_loss_val']
        log_resultados = estado['log_resultados']
        print(f"Retomando a partir da época {epoca_inicial + 1}/{num_epocas}\n")

    # 2. Loop de Épocas (Treino + Validação)
    for epoca in range(epoca_inicial, num_epocas):
        # --- FASE DE TREINO ---
        modelo.train() # Liga Dropout e autograd
        loss_treino_acumulada = 0.0
        
        loop_treino = tqdm(dl_treino, desc=f"Época {epoca+1}/{num_epocas} [Treino]")
        for batch in loop_treino:
            optimizer.zero_grad()
            loss = calcular_loss_batch(batch, modelo, istft, device, usar_pit=usar_pit, usar_fase_referencia=usar_fase_referencia)
            loss.backward()
            optimizer.step()
            
            loss_treino_acumulada += loss.item()
            loop_treino.set_postfix(loss=loss.item())
            
        media_loss_treino = loss_treino_acumulada / len(dl_treino)

        # --- FASE DE VALIDAÇÃO ---
        modelo.eval() # Desliga Dropout (não queremos aleatoriedade agora)
        loss_val_acumulada = 0.0
        
        # torch.no_grad() desliga o cálculo de derivadas. Economiza memória e acelera!
        with torch.no_grad():
            for batch in dl_val:
                loss = calcular_loss_batch(batch, modelo, istft, device, usar_pit=usar_pit, usar_fase_referencia=usar_fase_referencia)
                loss_val_acumulada += loss.item()
                
        media_loss_val = loss_val_acumulada / len(dl_val) if len(dl_val) > 0 else 0


        if media_loss_val < melhor_loss_val:
            melhor_loss_val = media_loss_val
            # Salvamos o modelo IMEDIATAMENTE.
            torch.save(modelo.state_dict(), caminho_modelo)
            status_save = "[SALVO - Melhor Época]"
        else:
            status_save = "[Ignorado - Loss maior]"

        # Anotando os resultados
        msg = f"Época {epoca+1} | Loss Treino: {media_loss_treino:.4f} | Loss Validação: {media_loss_val:.4f}"
        print(msg + "\n")
        log_resultados.append(msg + "\n")

        # Checkpoint de retomada -- salvo a cada época (não só nas melhores), pra poder
        # continuar exatamente daqui se o treino for interrompido.
        torch.save({
            'modelo': modelo.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoca': epoca,
            'melhor_loss_val': melhor_loss_val,
            'log_resultados': log_resultados,
        }, caminho_checkpoint)

    # 3. Fase de Teste Final (A prova de fogo)
    # Recarrega o melhor checkpoint salvo (pode não ser o da última época treinada)
    # para que a loss de teste reportada corresponda ao modelo realmente salvo em disco.
    modelo.load_state_dict(torch.load(caminho_modelo, map_location=device, weights_only=True))
    print("Iniciando avaliação final no conjunto de Teste (áudios inéditos)...")
    modelo.eval()
    loss_teste_acumulada = 0.0
    
    with torch.no_grad():
        for batch in tqdm(dl_teste, desc="Avaliando Teste"):
            loss = calcular_loss_batch(batch, modelo, istft, device, usar_pit=usar_pit, usar_fase_referencia=usar_fase_referencia)
            loss_teste_acumulada += loss.item()
            
    media_loss_teste = loss_teste_acumulada / len(dl_teste) if len(dl_teste) > 0 else 0
    
    msg_teste = f"\nRESULTADO FINAL: Loss SA-SDR (PIT) Médio no Conjunto de Teste = {media_loss_teste:.4f}\n"
    print(msg_teste)
    log_resultados.append("-" * 40 + "\n")
    log_resultados.append(msg_teste)

    # 4. Salvando Logs (o modelo já foi salvo nas linhas 284-290, sempre que uma
    # época batia o recorde de menor loss de validação -- salvar de novo aqui
    # sobrescreveria esse melhor checkpoint com os pesos da última época treinada,
    # que não é necessariamente a melhor).
    with open(caminho_log, "w", encoding='utf-8') as f:
        f.writelines(log_resultados)

    # Treino terminou normalmente -- o checkpoint de retomada não é mais necessário.
    if os.path.exists(caminho_checkpoint):
        os.remove(caminho_checkpoint)

    print(f"Treinamento concluído! Modelo salvo em '{caminho_modelo}' e log salvo em '{caminho_log}'.")

if __name__ == "__main__":
    treinar_modelo()