import os
import glob
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

class BarbershopDataset(Dataset):
    def __init__(self, data_dir, stage, seq_len=128):
        """
        stage: 'bass', 'tenor', or 'baritone'. Determines which voices are targets.
        """
        self.files = glob.glob(f"{data_dir}/*.npy")
        self.stage = stage
        self.seq_len = seq_len
        
        # Voice indices
        self.LEAD, self.BASS, self.TENOR, self.BARI = 0, 1, 2, 3

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        full_tensor = np.load(self.files[idx])
        V, T = full_tensor.shape
        
        # Random crop to seq_len
        if T > self.seq_len:
            start = np.random.randint(0, T - self.seq_len)
            x = full_tensor[:, start:start+self.seq_len]
        else:
            x = np.pad(full_tensor, ((0, 0), (0, self.seq_len - T)), constant_values=0)
            
        x = torch.from_numpy(x).long()
        mask = torch.ones_like(x, dtype=torch.bool)
        
        target_voice = None
        if self.stage == 'bass':
            target_voice = self.BASS
            mask[self.TENOR, :] = 0  # Completely absent
            mask[self.BARI, :] = 0   # Completely absent
        elif self.stage == 'tenor':
            target_voice = self.TENOR
            mask[self.BARI, :] = 0   # Completely absent
        elif self.stage == 'baritone':
            target_voice = self.BARI
            
        # Randomly mask the target voice (robustness to partial input)
        # Random float between 0.2 and 1.0 of the target voice is masked
        mask_ratio = np.random.uniform(0.2, 1.0)
        rand_mask = torch.rand(self.seq_len) > mask_ratio
        mask[target_voice, :] = rand_mask
        
        # The loss should only be calculated on the target voice's masked positions
        loss_mask = torch.zeros_like(mask, dtype=torch.bool)
        loss_mask[target_voice, :] = ~rand_mask
        
        return x, mask, loss_mask

def get_dataloader(data_dir, stage, batch_size=32):
    dataset = BarbershopDataset(data_dir, stage)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)