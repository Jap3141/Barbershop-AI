import json
import numpy as np
import os
from pathlib import Path

# Barbershop range constraints (MIDI pitches)
# We map MIDI 36 (C2) to 84 (C6) -> 48 discrete pitches
MIN_PITCH = 36
MAX_PITCH = 84
NUM_PITCHES = MAX_PITCH - MIN_PITCH

# Vocabulary: 0=Rest, 1=Hold, 2..49=Onset Pitch
VOCAB_SIZE = NUM_PITCHES + 2
REST_TOKEN = 0
HOLD_TOKEN = 1

VOICE_IDX = {"lead": 0, "bass": 1, "tenor": 2, "baritone": 3}

def quantize_notes(notes, step_size=0.125):
    """
    Quantizes note start/end to a fixed grid (e.g. 16th notes).
    step_size is in seconds for simplicity, though a tempo map is better for prod.
    """
    grid = []
    max_step = 0
    for n in notes:
        start_step = int(round(n['start'] / step_size))
        end_step = int(round(n['end'] / step_size))
        # Ensure minimum duration of 1 step
        if end_step <= start_step: end_step = start_step + 1
        pitch = np.clip(n['pitch'], MIN_PITCH, MAX_PITCH - 1)
        grid.append((start_step, end_step, pitch))
        max_step = max(max_step, end_step)
    return grid, max_step

def preprocess_dataset(manifest_path, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    with open(manifest_path, 'r') as f:
        manifest = json.load(f)
        
    for song in manifest:
        # First pass to find total song length
        max_len = 0
        quantized_tracks = {}
        for voice, notes in song['tracks'].items():
            q_notes, m_len = quantize_notes(notes)
            quantized_tracks[voice] = q_notes
            max_len = max(max_len, m_len)
            
        # Create tensor: (4_voices, time_steps)
        tensor = np.full((4, max_len), REST_TOKEN, dtype=np.int16)
        
        for voice, q_notes in quantized_tracks.items():
            vid = VOICE_IDX[voice]
            for (start, end, pitch) in q_notes:
                # Token value for pitch onset
                pitch_token = (pitch - MIN_PITCH) + 2
                
                # Check for out-of-range notes (logged, not clamped since we pre-clipped)
                if not (36 <= pitch <= 84):
                    print(f"Flagging out-of-range pitch {pitch} in {song['song_id']} ({voice})")
                
                tensor[vid, start] = pitch_token
                for step in range(start + 1, end):
                    tensor[vid, step] = HOLD_TOKEN
                    
        np.save(Path(out_dir) / f"{song['song_id']}.npy", tensor)
        
if __name__ == "__main__":
    preprocess_dataset("data/manifest.json", "data/processed")