import os
import torch
import torchaudio
import numpy as np
import soundfile as sf
from torch.utils.data import Dataset, DataLoader

class IC_BSS_Dataset(Dataset):
    def __init__(self, folder_path, segment_seconds=3.0, sample_rate=44100, n_fft=2048, hop_length=512, pasta_mix_referencia=None):
        """
        folder_path: Caminho para a pasta 'dataset_final'
        segment_seconds: Tamanho do recorte de áudio para manter o batch uniforme
        pasta_mix_referencia: se definido, carrega também mix_{id}.wav dessa pasta (mesmo
            id_str, mesmo recorte) e devolve a fase dela como 'mix_phase_referencia' --
            usado para testar reconstrução com a fase da mistura crua em vez da fase do ICA.
        """
        self.folder_path = folder_path
        self.segment_samples = int(segment_seconds * sample_rate)
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.sample_rate = sample_rate
        self.pasta_mix_referencia = pasta_mix_referencia
        
        # Mapeia todos os IDs de amostras disponíveis na pasta
        arquivos = [f for f in os.listdir(folder_path) if f.startswith('mix_') and f.endswith('.wav')]
        self.amostras_ids = sorted([f.split('_')[1].split('.')[0] for f in arquivos])
        
        # Transformada STFT do PyTorch
        self.stft = torchaudio.transforms.Spectrogram(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            power=None # Retorna o tensor complexo
        )

    def __len__(self):
        return len(self.amostras_ids)


    def load_wav(self, path):
        # Lê o áudio usando a biblioteca soundfile (que sabemos que funciona!)
        wave_np, sr = sf.read(path, dtype='float32')
        
        # O Soundfile lê Mono como [Amostras] e Estéreo como [Amostras, Canais].
        # O PyTorch exige o formato [Canais, Amostras]. Vamos consertar isso:
        if wave_np.ndim == 1:
            wave_np = np.expand_dims(wave_np, axis=0) # Vira [1, Amostras]
        else:
            wave_np = wave_np.T # Rotaciona para [Canais, Amostras]
            
        # Converte a matriz do NumPy para o Tensor do PyTorch
        return torch.from_numpy(wave_np), sr

    def process_stft(self, waveform):
        stft_complex = self.stft(waveform)
        magnitude = torch.abs(stft_complex)
        phase = torch.angle(stft_complex)
        log_magnitude = torch.log1p(magnitude * 10.0) 
        return log_magnitude, phase

    def __getitem__(self, idx):
        id_str = self.amostras_ids[idx]
        
        path_mix = os.path.join(self.folder_path, f"mix_{id_str}.wav")
        path_tpt = os.path.join(self.folder_path, f"target_{id_str}_trompete.wav")
        path_vln = os.path.join(self.folder_path, f"target_{id_str}_violino.wav")
        
        # Usando a nossa nova função em vez do torchaudio.load
        mix_wave, sr = self.load_wav(path_mix)
        tpt_wave, _ = self.load_wav(path_tpt)
        vln_wave, _ = self.load_wav(path_vln)

        mix_referencia_wave = None
        if self.pasta_mix_referencia is not None:
            path_mix_referencia = os.path.join(self.pasta_mix_referencia, f"mix_{id_str}.wav")
            mix_referencia_wave, _ = self.load_wav(path_mix_referencia)

        # Recorte Aleatório (Garante tensores do mesmo tamanho para o Batch)
        max_start = mix_wave.shape[1] - self.segment_samples
        if max_start > 0:
            start_idx = torch.randint(0, max_start, (1,)).item()
            mix_wave = mix_wave[:, start_idx : start_idx + self.segment_samples]
            tpt_wave = tpt_wave[:, start_idx : start_idx + self.segment_samples]
            vln_wave = vln_wave[:, start_idx : start_idx + self.segment_samples]
            if mix_referencia_wave is not None:
                mix_referencia_wave = mix_referencia_wave[:, start_idx : start_idx + self.segment_samples]
        else:
            pad_size = self.segment_samples - mix_wave.shape[1]
            mix_wave = torch.nn.functional.pad(mix_wave, (0, pad_size))
            tpt_wave = torch.nn.functional.pad(tpt_wave, (0, pad_size))
            vln_wave = torch.nn.functional.pad(vln_wave, (0, pad_size))
            if mix_referencia_wave is not None:
                mix_referencia_wave = torch.nn.functional.pad(mix_referencia_wave, (0, pad_size))

        # Processamento para o domínio da frequência
        mix_log_mag, mix_phase = self.process_stft(mix_wave)
        tpt_log_mag, _ = self.process_stft(tpt_wave)
        vln_log_mag, _ = self.process_stft(vln_wave)

        item = {
            'mix_mag': mix_log_mag,
            'tpt_mag': tpt_log_mag,
            'vln_mag': vln_log_mag,
            'mix_phase': mix_phase,
            'tpt_wave': tpt_wave,
            'vln_wave': vln_wave,
        }

        if mix_referencia_wave is not None:
            _, mix_phase_referencia = self.process_stft(mix_referencia_wave)
            item['mix_phase_referencia'] = mix_phase_referencia

        return item

# --- TESTANDO O DATALOADER ---
if __name__ == "__main__":
    dataset = IC_BSS_Dataset(folder_path=r".\dataset_final")
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    
    for batch in dataloader:
        print(f"Shape da Mistura (Entrada): {batch['mix_mag'].shape}")
        print(f"Shape do Trompete (Alvo): {batch['tpt_mag'].shape}")
        print(f"Shape do Violino (Alvo): {batch['vln_mag'].shape}")
        break