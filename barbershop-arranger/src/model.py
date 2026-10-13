import torch
import torch.nn as nn
import torch.nn.functional as F

class CoconetBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 1D Convolution over time steps
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        res = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + res)

class BarbershopInfiller(nn.Module):
    def __init__(self, vocab_size=50, num_voices=4, embed_dim=64, hidden_dim=128, num_blocks=8):
        super().__init__()
        self.vocab_size = vocab_size
        self.num_voices = num_voices
        
        # Embedding for the tokens
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        
        # Input channel size: 4 voices * (embed_dim + 1 binary mask channel)
        in_channels = num_voices * (embed_dim + 1)
        
        self.initial_conv = nn.Conv1d(in_channels, hidden_dim, kernel_size=1)
        self.blocks = nn.ModuleList([CoconetBlock(hidden_dim) for _ in range(num_blocks)])
        
        # Output: per-voice distributions
        self.final_conv = nn.Conv1d(hidden_dim, num_voices * vocab_size, kernel_size=1)

    def forward(self, x, mask):
        """
        x: (Batch, Voices, Time) integer tokens
        mask: (Batch, Voices, Time) binary mask (1 = given, 0 = masked/to-predict)
        """
        B, V, T = x.shape
        
        # Embed tokens. Masked inputs should theoretically be zeroed before embedding, 
        # or we just rely on the mask channel to tell the network to ignore them.
        # Zeroing out masked tokens explicitly:
        x_masked = x * mask.long()
        emb = self.token_emb(x_masked) # (B, V, T, E)
        
        # Reshape and append mask
        # emb: (B, V, E, T)
        emb = emb.permute(0, 1, 3, 2)
        mask_expanded = mask.unsqueeze(2).float() # (B, V, 1, T)
        
        # Concat along feature dimension per voice: (B, V, E+1, T)
        net_in = torch.cat([emb, mask_expanded], dim=2)
        
        # Flatten voices and features into channels: (B, V*(E+1), T)
        net_in = net_in.view(B, V * (emb.shape[2] + 1), T)
        
        # Pass through CNN
        h = F.relu(self.initial_conv(net_in))
        for block in self.blocks:
            h = block(h)
            
        # Final logits
        logits = self.final_conv(h) # (B, V*Vocab, T)
        logits = logits.view(B, V, self.vocab_size, T)
        
        return logits