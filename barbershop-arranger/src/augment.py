import os
import glob
import numpy as np
from pathlib import Path

# Vocabulary offsets
REST_TOKEN = 0
HOLD_TOKEN = 1
MIN_PITCH_TOKEN = 2
MAX_PITCH_TOKEN = 49

def transpose_tensor(tensor, semitones):
    """
    Transposes the tensor by N semitones. 
    Returns None if transposition pushes any note out of valid range.
    """
    transposed = np.copy(tensor)
    
    # Only shift tokens that are onsets (>= MIN_PITCH_TOKEN)
    onsets_mask = transposed >= MIN_PITCH_TOKEN
    
    if not np.any(onsets_mask):
        return transposed
        
    shifted_onsets = transposed[onsets_mask] + semitones
    
    # Reject if out of global range (could also reject based on strict voice tessitura here)
    if np.any(shifted_onsets < MIN_PITCH_TOKEN) or np.any(shifted_onsets > MAX_PITCH_TOKEN):
        return None
        
    transposed[onsets_mask] = shifted_onsets
    return transposed

def augment_dataset(processed_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    files = glob.glob(f"{processed_dir}/*.npy")
    
    valid_count = 0
    for f in files:
        song_id = Path(f).stem
        tensor = np.load(f)
        
        # Transpose from -6 to +5 semitones (all 12 keys)
        for shift in range(-6, 6):
            aug_tensor = transpose_tensor(tensor, shift)
            if aug_tensor is not None:
                out_path = Path(out_dir) / f"{song_id}_shift{shift}.npy"
                np.save(out_path, aug_tensor)
                valid_count += 1
                
    print(f"Augmentation complete. Total training examples: {valid_count}")

if __name__ == "__main__":
    augment_dataset("data/processed", "data/augmented")