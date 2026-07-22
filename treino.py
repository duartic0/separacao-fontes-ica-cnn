import torch
import torch.nn as nn
import torch.optim as optim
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

# ==============================================================================
# O NOVO MOTOR DE TREINAMENTO (Com Splits, Validação e Teste)
# ==============================================================================
def calcular_loss_batch(batch, modelo, criterion, device):
    """Função auxiliar para não repetir o cálculo do erro."""
    mix_mag = batch['mix_mag'].to(device)
    tpt_mag = batch['tpt_mag'].to(device)
    vln_mag = batch['vln_mag'].to(device)

    mascaras = modelo(mix_mag)
    
    mic_1 = mix_mag[:, 0:1, :, :]
    mic_2 = mix_mag[:, 1:2, :, :]
    
    est_tpt = (mascaras[:, 0:1, :, :] * mic_1) + (mascaras[:, 1:2, :, :] * mic_2)
    est_vln = (mascaras[:, 2:3, :, :] * mic_1) + (mascaras[:, 3:4, :, :] * mic_2)

    loss_tpt = criterion(est_tpt, tpt_mag)
    loss_vln = criterion(est_vln, vln_mag)
    return loss_tpt + loss_vln

def treinar_modelo(folder_path=r".\dataset_final", caminho_modelo="modelo_bss_hibrido.pth", caminho_log="historico_treinamento.txt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Dispositivo: {device}\n")

    # 1. Carregando e DIVIDINDO o Dataset
    print(f"Mapeando arquivos em '{folder_path}' e criando splits...")
    dataset_total = IC_BSS_Dataset(folder_path=folder_path)
    
    tamanho_total = len(dataset_total)
    tamanho_treino = int(0.8 * tamanho_total)
    tamanho_val = int(0.1 * tamanho_total)
    # O teste fica com o que sobrar para evitar erro de arredondamento
    tamanho_teste = tamanho_total - tamanho_treino - tamanho_val 

    # random_split faz a mágica de separar os índices sem mexer nos arquivos!
    ds_treino, ds_val, ds_teste = random_split(
        dataset_total, [tamanho_treino, tamanho_val, tamanho_teste]
    )

    print(f"Total de áudios: {tamanho_total}")
    print(f"Treino: {len(ds_treino)} | Validação: {len(ds_val)} | Teste: {len(ds_teste)}\n")

    # Criando os 3 DataLoaders (Apenas o treino é embaralhado)
    dl_treino = DataLoader(ds_treino, batch_size=4, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=4, shuffle=False)
    dl_teste = DataLoader(ds_teste, batch_size=4, shuffle=False)

    modelo = ModeloBSS_Hibrido().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(modelo.parameters(), lr=0.001)

    num_epocas = 10
    
    # Variável para guardar os resultados e salvar no .txt depois
    log_resultados = [f"Resumo do Treinamento - Total Áudios: {tamanho_total}\n"]
    log_resultados.append("-" * 40 + "\n")


    melhor_loss_val = float('inf')

    # 2. Loop de Épocas (Treino + Validação)
    for epoca in range(num_epocas):
        # --- FASE DE TREINO ---
        modelo.train() # Liga Dropout e autograd
        loss_treino_acumulada = 0.0
        
        loop_treino = tqdm(dl_treino, desc=f"Época {epoca+1}/{num_epocas} [Treino]")
        for batch in loop_treino:
            optimizer.zero_grad()
            loss = calcular_loss_batch(batch, modelo, criterion, device)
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
                loss = calcular_loss_batch(batch, modelo, criterion, device)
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

    # 3. Fase de Teste Final (A prova de fogo)
    print("Iniciando avaliação final no conjunto de Teste (áudios inéditos)...")
    modelo.eval()
    loss_teste_acumulada = 0.0
    
    with torch.no_grad():
        for batch in tqdm(dl_teste, desc="Avaliando Teste"):
            loss = calcular_loss_batch(batch, modelo, criterion, device)
            loss_teste_acumulada += loss.item()
            
    media_loss_teste = loss_teste_acumulada / len(dl_teste) if len(dl_teste) > 0 else 0
    
    msg_teste = f"\nRESULTADO FINAL: MSE Médio no Conjunto de Teste = {media_loss_teste:.4f}\n"
    print(msg_teste)
    log_resultados.append("-" * 40 + "\n")
    log_resultados.append(msg_teste)

    # 4. Salvando Modelo e Logs
    torch.save(modelo.state_dict(), caminho_modelo)

    with open(caminho_log, "w", encoding='utf-8') as f:
        f.writelines(log_resultados)

    print(f"Treinamento concluído! Modelo salvo em '{caminho_modelo}' e log salvo em '{caminho_log}'.")

if __name__ == "__main__":
    treinar_modelo()