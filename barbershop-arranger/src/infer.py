import torch
import numpy as np
from src.model import BarbershopInfiller

class VoiceArrangerAPI:
    def __init__(self, checkpoints_dir="checkpoints"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.models = {}
        
        # Load weights for all 3 models
        for stage in ['bass', 'tenor', 'baritone']:
            model = BarbershopInfiller().to(self.device)
            # Example path: checkpoints/bass/epoch_50.pt
            # (In production, you'd dynamically find the latest/best checkpoint)
            try:
                model.load_state_dict(torch.load(f"{checkpoints_dir}/{stage}/epoch_50.pt", map_location=self.device))
                model.eval()
                self.models[stage] = model
            except FileNotFoundError:
                print(f"Warning: Checkpoint for {stage} not found. Running initialized weights.")
                self.models[stage] = model

    @torch.no_grad()
    def _infill(self, stage, context_tensor, partial_mask, steps=5, temperature=1.0):
        """
        context_tensor: (4, T) numpy array containing known context
        partial_mask: (4, T) boolean array (True = fixed, False = to be generated)
        """
        model = self.models[stage]
        x = torch.from_numpy(context_tensor).unsqueeze(0).to(self.device).long()
        mask = torch.from_numpy(partial_mask).unsqueeze(0).to(self.device).bool()
        
        V, T = context_tensor.shape
        target_voice = {'bass': 1, 'tenor': 2, 'baritone': 3}[stage]
        
        # Initialize masked positions randomly or with rests
        # In a strict Coconet setup, we repeatedly sample and replace
        
        for step in range(steps):
            logits = model(x, mask) # (1, V, Vocab, T)
            target_logits = logits[0, target_voice, :, :] # (Vocab, T)
            
            # Apply temperature
            if temperature != 1.0:
                target_logits = target_logits / temperature
                
            probs = torch.softmax(target_logits, dim=0) # (Vocab, T)
            
            # Sample from distribution
            sampled = torch.multinomial(probs.T, 1).squeeze(-1) # (T,)
            
            # Update x only at positions where mask is False for the target voice
            update_mask = ~mask[0, target_voice, :]
            x[0, target_voice, update_mask] = sampled[update_mask]
            
            # Optional: In blocked Gibbs, we can dynamically change the mask 
            # to refine the prediction, but for "fast draft" 1 step is enough.
            
        return x.squeeze(0).cpu().numpy()

    def generate_bass(self, lead_track, partial_bass=None, bass_mask=None, fast_draft=False):
        """
        Condition: Lead. Target: Bass.
        """
        T = len(lead_track)
        tensor = np.zeros((4, T), dtype=np.int16)
        tensor[0, :] = lead_track
        
        mask = np.zeros((4, T), dtype=bool)
        mask[0, :] = True # Lead is fully given
        
        if partial_bass is not None and bass_mask is not None:
            tensor[1, :] = partial_bass
            mask[1, :] = bass_mask
            
        steps = 1 if fast_draft else 5
        return self._infill('bass', tensor, mask, steps=steps)

    def generate_tenor(self, lead_track, bass_track, partial_tenor=None, tenor_mask=None, fast_draft=False):
        T = len(lead_track)
        tensor = np.zeros((4, T), dtype=np.int16)
        tensor[0, :], tensor[1, :] = lead_track, bass_track
        
        mask = np.zeros((4, T), dtype=bool)
        mask[0, :] = True
        mask[1, :] = True 
        
        if partial_tenor is not None and tenor_mask is not None:
            tensor[2, :] = partial_tenor
            mask[2, :] = tenor_mask
            
        return self._infill('tenor', tensor, mask, steps=(1 if fast_draft else 5))

    def generate_baritone(self, lead, bass, tenor, partial_bari=None, bari_mask=None, fast_draft=False):
        T = len(lead)
        tensor = np.zeros((4, T), dtype=np.int16)
        tensor[0, :], tensor[1, :], tensor[2, :] = lead, bass, tenor
        
        mask = np.zeros((4, T), dtype=bool)
        mask[0, :] = True
        mask[1, :] = True
        mask[2, :] = True
        
        if partial_bari is not None and bari_mask is not None:
            tensor[3, :] = partial_bari
            mask[3, :] = bari_mask
            
        return self._infill('baritone', tensor, mask, steps=(1 if fast_draft else 5))