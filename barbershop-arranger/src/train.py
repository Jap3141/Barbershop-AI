import argparse
import torch
import torch.nn.functional as F
import torch.optim as optim
from pathlib import Path
from model import BarbershopInfiller
from stitch import get_dataloader

def train_model(stage, data_dir, epochs=50, lr=1e-3, batch_size=64):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training {stage} model on {device}...")
    
    model = BarbershopInfiller().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    dataloader = get_dataloader(data_dir, stage, batch_size)
    
    checkpoint_dir = Path(f"checkpoints/{stage}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        
        for batch_idx, (x, mask, loss_mask) in enumerate(dataloader):
            x, mask, loss_mask = x.to(device), mask.to(device), loss_mask.to(device)
            
            optimizer.zero_grad()
            logits = model(x, mask) # (B, V, Vocab, T)
            
            # Compute cross entropy only on the masked positions of the target voice
            # Flatten to (B*V*T, Vocab)
            logits_flat = logits.permute(0, 1, 3, 2).reshape(-1, logits.shape[2])
            x_flat = x.reshape(-1)
            loss_mask_flat = loss_mask.reshape(-1)
            
            # Avoid calculating loss if nothing is masked (rare edge case)
            if loss_mask_flat.sum() == 0:
                continue
                
            loss = F.cross_entropy(logits_flat[loss_mask_flat], x_flat[loss_mask_flat])
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(dataloader):.4f}")
        
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), checkpoint_dir / f"epoch_{epoch+1}.pt")
            
    print(f"Finished training {stage}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=['bass', 'tenor', 'baritone'])
    parser.add_argument("--data_dir", type=str, default="data/augmented")
    args = parser.parse_args()
    
    train_model(args.stage, args.data_dir)