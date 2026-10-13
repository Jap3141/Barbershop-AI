import os
import glob
import json
import pretty_midi
import numpy as np
from pathlib import Path

VOICE_NAMES = ["lead", "bass", "tenor", "baritone"]
# Typical barbershop ranges (MIDI pitch) for heuristic fallback
# Tenor: G3-G5 (55-79), Lead: C3-A4 (48-69), Bari: G2-E4 (43-64), Bass: E2-C4 (40-60)
MEDIAN_PITCH_ORDER = ["tenor", "lead", "baritone", "bass"] # Highest to lowest

def get_track_notes(track):
    """Extracts note events from a pretty_midi track."""
    return [{"start": n.start, "end": n.end, "pitch": n.pitch, "velocity": n.velocity} for n in track.notes]

def ingest_directory(raw_dir, output_manifest):
    """
    Walks the raw data directory, parses MIDI files, assigns voices,
    and outputs a normalized JSON manifest.
    """
    manifest = []
    raw_path = Path(raw_dir)
    
    for song_dir in raw_path.iterdir():
        if not song_dir.is_dir(): continue
        
        song_id = song_dir.name
        voices_data = {v: None for v in VOICE_NAMES}
        
        # Check for separated files: name_lead.mid, name_bass.mid, etc.
        midi_files = glob.glob(str(song_dir / "*.mid")) + glob.glob(str(song_dir / "*.midi"))
        
        if len(midi_files) >= 4:
            for mf in midi_files:
                fname = Path(mf).stem.lower()
                for v in VOICE_NAMES:
                    if v in fname:
                        pm = pretty_midi.PrettyMIDI(mf)
                        if pm.instruments:
                            voices_data[v] = get_track_notes(pm.instruments[0])
                        break
        
        elif len(midi_files) == 1:
            pm = pretty_midi.PrettyMIDI(midi_files[0])
            if len(pm.instruments) < 4:
                print(f"ERROR: {song_id} has fewer than 4 tracks. Skipping.")
                continue
                
            assigned = 0
            for inst in pm.instruments:
                tname = inst.name.lower()
                for v in VOICE_NAMES:
                    if v in tname and voices_data[v] is None:
                        voices_data[v] = get_track_notes(inst)
                        assigned += 1
                        break
                        
            if assigned < 4:
                print(f"WARNING: {song_id} missing track names. Using pitch heuristic.")
                # Sort tracks by median pitch, highest to lowest
                tracks_with_pitch = []
                for inst in pm.instruments:
                    if not inst.notes: continue
                    median_pitch = np.median([n.pitch for n in inst.notes])
                    tracks_with_pitch.append((median_pitch, inst))
                
                tracks_with_pitch.sort(key=lambda x: x[0], reverse=True)
                if len(tracks_with_pitch) >= 4:
                    for i, v in enumerate(MEDIAN_PITCH_ORDER):
                        voices_data[v] = get_track_notes(tracks_with_pitch[i][1])
                else:
                    print(f"ERROR: {song_id} heuristic failed (empty tracks). Skipping.")
                    continue
        else:
            print(f"ERROR: {song_id} contains invalid number of MIDI files.")
            continue
            
        if all(voices_data[v] is not None for v in VOICE_NAMES):
            manifest.append({
                "song_id": song_id,
                "tracks": voices_data
            })
        else:
            print(f"ERROR: {song_id} failed to resolve 4 voices.")
            
    with open(output_manifest, 'w') as f:
        json.dump(manifest, f)
    print(f"Ingested {len(manifest)} songs successfully.")

if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    ingest_directory("data/raw", "data/manifest.json")