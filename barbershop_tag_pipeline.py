"""
barbershop_tag_pipeline.py

Pulls tags from barbershoptags.com, downloads the isolated per-voice
learning tracks (Tenor/Lead/Bari/Bass MP3s), transcribes each to MIDI,
and merges them into a single multi-track MIDI file (one track/channel
per voice part). Optionally also exports MusicXML.

Why audio instead of the sheet music image:
The API's "SheetMusic" field is a raster image (not MusicXML/MIDI), so
getting notes out of it requires OMR (optical music recognition), which
is error-prone. The per-part MP3s are already split by voice for you,
and monophonic pitch tracking (one voice at a time) is a much more
reliable problem than OMR or polyphonic transcription.

Setup:
    pip install requests basic-pitch pretty_midi music21 --break-system-packages

Usage:
    python barbershop_tag_pipeline.py --query "love" --n 5 --outdir ./out
    python barbershop_tag_pipeline.py --collection classic --n 20 --musicxml

Notes:
- Only processes tags that have all four learning tracks available.
- Be a polite API citizen: this script rate-limits requests and
  identifies itself via the `client` parameter. Set CLIENT_NAME below
  to something identifying your project, and consider emailing the
  site (they explicitly invite contact from API developers) before
  doing a large bulk pull.
- Transcription quality depends on basic-pitch's monophonic accuracy
  and the quality/cleanliness of the source recording. Treat output
  MIDI as a first draft to clean up in a DAW/notation editor, not a
  finished transcription.
"""

import argparse
import os
import time
import xml.etree.ElementTree as ET
import soundfile as sf
import librosa

import requests

API_BASE = "https://www.barbershoptags.com/api.php"
DOWNLOAD_DELAY = 1.0  # seconds between HTTP requests -- be polite to their server
CLIENT_NAME = "barbershop-melody-tool"  # change to something identifying your project

PART_FIELDS = ["Tenor", "Lead", "Bari", "Bass"]
# General MIDI program 52 = "Choir Aahs" -- a reasonable default voice timbre
VOICE_PROGRAM = 52


def query_tags(q=None, n=10, start=1, learning_only=True, sheetmusic=None, collection=None):
    """Query the barbershoptags.com API and return a list of tag dicts."""
    params = {"n": n, "start": start, "client": CLIENT_NAME}
    if q:
        params["q"] = q
    if learning_only:
        params["Learning"] = "Yes"
    if sheetmusic is not None:
        params["SheetMusic"] = "Yes" if sheetmusic else "No"
    if collection:
        params["Collection"] = collection

    resp = requests.get(API_BASE, params=params, timeout=20)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)

    tags = []
    for tag_el in root.findall("tag"):
        tag = {}
        for child in tag_el:
            if child.tag == "videos":
                continue  # not needed for this pipeline
            tag[child.tag] = child.text or ""
            # capture the URL from part fields, which use an attribute + text
            if child.tag in PART_FIELDS or child.tag in ("SheetMusic", "AllParts", "Notation"):
                tag[child.tag] = child.text or ""
        tags.append(tag)
    return tags


def safe_name(s, maxlen=40):
    return "".join(c if c.isalnum() else "_" for c in s)[:maxlen] or "untitled"


def download_file(url, dest_path):
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    with open(dest_path, "wb") as f:
        f.write(r.content)


def fetch_tag_parts(tag, outdir):
    """Download the four per-voice learning tracks for a tag, if present."""
    tag_dir = os.path.join(outdir, f"{tag['id']}_{safe_name(tag.get('Title', ''))}")
    os.makedirs(tag_dir, exist_ok=True)

    downloaded = {}
    for part in PART_FIELDS:
        url = tag.get(part)
        if url:
            dest = os.path.join(tag_dir, f"{part}.mp3")
            try:
                download_file(url, dest)
                downloaded[part] = dest
            except requests.RequestException as e:
                print(f"    Failed to download {part} for tag {tag['id']}: {e}")
            time.sleep(DOWNLOAD_DELAY)
    return tag_dir, downloaded


def transcribe_part_to_midi(audio_path, midi_path):
    """Monophonic audio -> MIDI using Spotify's basic-pitch with strict mono settings."""
    from basic_pitch.inference import predict_and_save
    from basic_pitch import ICASSP_2022_MODEL_PATH

    temp_wav = audio_path.replace(".mp3", "_mono.wav")
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=False)
        isolated_audio = y[0] if y.ndim == 2 else y
        sf.write(temp_wav, isolated_audio, sr)
    except Exception as e:
        print(f"    Failed to split stereo for {audio_path}: {e}")
        temp_wav = audio_path

    out_dir = os.path.dirname(midi_path)
    predict_and_save(
        [temp_wav],
        output_directory=out_dir,
        save_midi=True,
        sonify_midi=False,
        save_model_outputs=False,
        save_notes=False,
        model_or_model_path=ICASSP_2022_MODEL_PATH,
        # Monophonic tuning parameters
        onset_threshold=0.6,          # Higher threshold reduces extra note triggers
        frame_threshold=0.4,          # Requires stronger pitch confidence
        minimum_note_length=100,      # Ignores tiny accidental glitches (<100ms)
    )

    if temp_wav != audio_path and os.path.exists(temp_wav):
        os.remove(temp_wav)

    stem = os.path.splitext(os.path.basename(temp_wav))[0]
    generated = os.path.join(out_dir, f"{stem}_basic_pitch.mid")
    if os.path.exists(generated) and generated != midi_path:
        os.replace(generated, midi_path)


def enforce_monophonic(notes):
    """Filter a list of PrettyMIDI notes so no two notes overlap in time."""
    if not notes:
        return []
    
    # Sort notes by start time, then by velocity (loudness) descending
    sorted_notes = sorted(notes, key=lambda n: (n.start, -n.velocity))
    mono_notes = []
    
    for note in sorted_notes:
        if not mono_notes:
            mono_notes.append(note)
            continue
        
        prev = mono_notes[-1]
        # If this note starts before the previous note ends, truncate or skip
        if note.start < prev.end:
            # If it starts at the exact same time, keep the louder one (already sorted)
            if note.start == prev.start:
                continue
            # Otherwise, cap the previous note's end time to the start of this note
            prev.end = note.start
        
        if note.end > note.start:  # Ensure valid note duration
            mono_notes.append(note)
            
    return mono_notes

def merge_parts_to_multitrack(part_midis, out_path):
    """Combine four single-part MIDI files into one multi-track MIDI file."""
    import pretty_midi

    merged = pretty_midi.PrettyMIDI()
    for part in PART_FIELDS:
        path = part_midis.get(part)
        if not path or not os.path.exists(path):
            continue
        src = pretty_midi.PrettyMIDI(path)
        if not src.instruments:
            continue
        
        inst = pretty_midi.Instrument(program=VOICE_PROGRAM, name=part)
        # Apply the monophonic filter before attaching notes to the track
        inst.notes = enforce_monophonic(src.instruments[0].notes)
        merged.instruments.append(inst)

    if not merged.instruments:
        raise RuntimeError("No parts transcribed successfully; nothing to merge.")
    merged.write(out_path)


def midi_to_musicxml(midi_path, xml_path):
    """Optional: convert the merged MIDI to MusicXML with music21."""
    from music21 import converter

    score = converter.parse(midi_path)
    score.write("musicxml", fp=xml_path)


def process_tag(tag, outdir, want_musicxml=False):
    title = tag.get("Title", "untitled")
    print(f"Processing: {title} (id {tag['id']})")

    tag_dir, part_audio = fetch_tag_parts(tag, outdir)
    if len(part_audio) < 4:
        print(f"  Skipping: only {len(part_audio)}/4 parts downloaded")
        return None

    part_midis = {}
    for part, audio_path in part_audio.items():
        midi_path = os.path.join(tag_dir, f"{part}.mid")
        try:
            transcribe_part_to_midi(audio_path, midi_path)
            part_midis[part] = midi_path
        except Exception as e:
            print(f"    Transcription failed for {part}: {e}")

    if len(part_midis) < 4:
        print(f"  Skipping merge: only {len(part_midis)}/4 parts transcribed")
        return None

    merged_path = os.path.join(tag_dir, f"{safe_name(title)}_merged.mid")
    merge_parts_to_multitrack(part_midis, merged_path)
    print(f"  Wrote merged MIDI: {merged_path}")

    if want_musicxml:
        xml_path = merged_path.replace(".mid", ".musicxml")
        try:
            midi_to_musicxml(merged_path, xml_path)
            print(f"  Wrote MusicXML: {xml_path}")
        except Exception as e:
            print(f"    MusicXML export failed: {e}")

    return merged_path


def main():
    ap = argparse.ArgumentParser(description="barbershoptags.com -> 4-part MIDI pipeline")
    ap.add_argument("--query", default=None, help="Search term (title/arranger)")
    ap.add_argument("--n", type=int, default=5, help="Max number of tags to fetch")
    ap.add_argument("--start", type=int, default=1, help="Result offset (1-based)")
    ap.add_argument("--collection", default=None, help="e.g. classic, easytags, 100")
    ap.add_argument("--outdir", default="./barbershop_out")
    ap.add_argument("--musicxml", action="store_true", help="Also export MusicXML")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    tags = query_tags(q=args.query, n=args.n, start=args.start, collection=args.collection)
    print(f"Found {len(tags)} tags with learning tracks")

    results = []
    for tag in tags:
        merged = process_tag(tag, args.outdir, want_musicxml=args.musicxml)
        if merged:
            results.append(merged)

    print(f"\nDone. {len(results)}/{len(tags)} tags successfully converted.")


if __name__ == "__main__":
    main()
