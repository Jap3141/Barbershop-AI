import pretty_midi
import numpy as np
from src.infer import VoiceArrangerAPI
from src.ingest import get_track_notes
from src.preprocess import quantize_notes, MIN_PITCH, REST_TOKEN, HOLD_TOKEN

# 1. Load the raw MIDI file
# midi_path = "C:\\Users\\jacob\\Documents\\Personal Coding\\Barbershop AI\\barbershop-arranger\\tests\\Light House Medley in C.mid"
# midi_path = "C:\\Users\\jacob\\Documents\\Personal Coding\\Barbershop AI\\barbershop-arranger\\tests\\test melody 2.mid"
midi_path = "C:\\Users\\jacob\\Documents\\Personal Coding\\Barbershop AI\\barbershop-arranger\\tests\\Brightly Beams Melody.mid"
pm = pretty_midi.PrettyMIDI(midi_path)
notes = get_track_notes(pm.instruments[0])

# Quantize using default 0.125 step size
q_notes, max_len = quantize_notes(notes, step_size=0.125)

# 2. Convert to the model's token vocabulary
lead_track = np.full((max_len,), REST_TOKEN, dtype=np.int16)
for (start, end, pitch) in q_notes:
    pitch_token = (pitch - MIN_PITCH) + 2
    lead_track[start] = pitch_token
    for step in range(start + 1, end):
        if step < max_len:
            lead_track[step] = HOLD_TOKEN

# 3. Run Inference
arranger = VoiceArrangerAPI(checkpoints_dir="checkpoints")

print("Generating Bass...")
bass_tensor = arranger.generate_bass(lead_track, fast_draft=False)

print("Generating Tenor...")
tenor_tensor = arranger.generate_tenor(lead_track, bass_tensor[1, :], fast_draft=False)

print("Generating Baritone...")
baritone_tensor = arranger.generate_baritone(lead_track, bass_tensor[1, :], tenor_tensor[2, :], fast_draft=False)

# 4. Decode the tensor back to a MIDI file
output_midi = pretty_midi.PrettyMIDI()
step_size = 0.125
voice_names = ["Lead", "Bass", "Tenor", "Baritone"]

for voice_idx in range(4):
    track_tokens = baritone_tensor[voice_idx, :]
    
    # Program 52 is "Choir Aahs" in General MIDI
    inst = pretty_midi.Instrument(program=52, name=voice_names[voice_idx])
    
    current_pitch = None
    start_step = 0
    
    for step, token in enumerate(track_tokens):
        if token >= 2:  # New note onset
            # Close the previous note if one was playing
            if current_pitch is not None:
                note = pretty_midi.Note(velocity=100, pitch=current_pitch, 
                                        start=start_step * step_size, 
                                        end=step * step_size)
                inst.notes.append(note)
            
            # Map token back to MIDI pitch
            current_pitch = (token - 2) + MIN_PITCH
            start_step = step
            
        elif token == REST_TOKEN:  # Rest
            # Close the previous note
            if current_pitch is not None:
                note = pretty_midi.Note(velocity=100, pitch=current_pitch, 
                                        start=start_step * step_size, 
                                        end=step * step_size)
                inst.notes.append(note)
                current_pitch = None
                
        elif token == HOLD_TOKEN:  # Hold
            pass  # Continue holding the current note
            
    # Catch any trailing note at the very end of the sequence
    if current_pitch is not None:
        note = pretty_midi.Note(velocity=100, pitch=current_pitch, 
                                start=start_step * step_size, 
                                end=len(track_tokens) * step_size)
        inst.notes.append(note)
        
    output_midi.instruments.append(inst)

output_midi.write("brightly_beams1.mid")
print("Generation complete! Saved to generated_barbershop.mid")