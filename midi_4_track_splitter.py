import os
import sys
import glob
import argparse
from typing import List, Tuple, Dict

# Ensure mido is available or provide clear error instructions
try:
    import mido
    from mido import MidiFile, MidiTrack, Message, MetaMessage
    HAS_MIDO = True
except ImportError:
    HAS_MIDO = False

# Standard voice parts for 4-part arrangement
VOICE_PARTS = ["tenor", "lead", "baritone", "bass"]


def sanitize_filename(filename: str) -> str:
    """Sanitizes string to be safe for filesystem path names."""
    invalid = '<>:"/\\|?*'
    for char in invalid:
        filename = filename.replace(char, '_')
    return filename.strip()


def count_note_tracks(midi: 'MidiFile') -> int:
    """
    Counts how many tracks in the MIDI file actually contain Note On messages.
    """
    note_track_count = 0
    for track in midi.tracks:
        has_notes = any(msg.type == 'note_on' and msg.velocity > 0 for msg in track)
        if has_notes:
            note_track_count += 1
    return note_track_count


def split_midi_tracks(
    file_path: str,
    output_base_dir: str,
    mode: str = "notes",
    preserve_tempo: bool = True
) -> Tuple[bool, str, List[str]]:
    """
    Splits a MIDI file into 4 separate files if it meets the 4-track condition.
    
    :param file_path: Path to the input .mid / .midi file.
    :param output_base_dir: Parent output folder.
    :param mode: "total" (exactly 4 MIDI track chunks) or "notes" (exactly 4 tracks with note data).
    :param preserve_tempo: Include tempo/time-sig meta events from track 0 in all split tracks.
    :return: (Success status, Summary message, List of output files generated)
    """
    if not HAS_MIDO:
        return False, "Error: 'mido' module is not installed.", []

    try:
        midi = MidiFile(file_path)
    except Exception as e:
        return False, f"Failed to parse MIDI file: {str(e)}", []

    num_tracks = len(midi.tracks)
    num_note_tracks = count_note_tracks(midi)

    # Validate condition
    if mode == "total" and num_tracks != 4:
        return False, f"Skipped: Has {num_tracks} total tracks (requires exactly 4).", []
    elif mode == "notes" and num_note_tracks != 4:
        return False, f"Skipped: Has {num_note_tracks} note tracks (requires exactly 4).", []

    # Prepare output folder named with _4Part suffix
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    folder_name = base_name if base_name.endswith("_4Part") else f"{base_name}_4Part"
    folder_name = sanitize_filename(folder_name)
    song_output_dir = os.path.join(output_base_dir, folder_name)

    os.makedirs(song_output_dir, exist_ok=True)

    tempo_and_meta_events = []
    if preserve_tempo:
        # Collect global synchronization events (tempo, time sig, key sig)
        # Usually found in Track 0
        abs_time = 0
        for msg in midi.tracks[0]:
            abs_time += msg.time
            if msg.is_meta and msg.type in ['set_tempo', 'time_signature', 'key_signature', 'smpte_offset']:
                tempo_and_meta_events.append((abs_time, msg.copy()))

    # Determine target tracks to extract
    target_track_indices = []
    if mode == "total":
        target_track_indices = list(range(4))
    else: # mode == "notes"
        for idx, track in enumerate(midi.tracks):
            if any(msg.type == 'note_on' and msg.velocity > 0 for msg in track):
                target_track_indices.append(idx)

    created_files = []
    for rank, track_idx in enumerate(target_track_indices, start=1):
        src_track = midi.tracks[track_idx]
        
        # Assign voice part label (tenor, lead, baritone, bass)
        part_name = VOICE_PARTS[rank - 1] if rank <= len(VOICE_PARTS) else f"part_{rank}"

        out_midi = MidiFile(type=1, ticks_per_beat=midi.ticks_per_beat)
        out_track = MidiTrack()
        out_midi.tracks.append(out_track)

        # Set internal track name meta event
        out_track.append(MetaMessage('track_name', name=part_name, time=0))

        # Convert track messages to absolute ticks
        track_events = []
        curr_time = 0
        for msg in src_track:
            # Skip old track_name events to replace with part_name
            if msg.is_meta and msg.type == 'track_name':
                continue
            curr_time += msg.time
            track_events.append((curr_time, msg.copy()))

        # Merge tempo/meta events if requested and not already present
        all_events = list(track_events)
        if preserve_tempo and track_idx != 0:
            existing_metas = set(m[1].type for m in track_events if m[1].is_meta)
            for meta_time, meta_msg in tempo_and_meta_events:
                # Add tempo/time-sig meta events if missing
                if meta_msg.type not in existing_metas:
                    all_events.append((meta_time, meta_msg))

        # Sort all events chronologically by absolute tick
        all_events.sort(key=lambda x: x[0])

        # Convert back to relative delta times
        prev_time = 0
        for abs_t, msg in all_events:
            delta = abs_t - prev_time
            msg.time = max(0, delta)
            out_track.append(msg)
            prev_time = abs_t

        out_filename = f"{base_name}_{part_name}.mid"
        out_filepath = os.path.join(song_output_dir, out_filename)
        
        try:
            out_midi.save(out_filepath)
            created_files.append(out_filepath)
        except Exception as e:
            return False, f"Failed writing output split file: {str(e)}", created_files

    return True, f"Successfully split into 4 tracks inside '{folder_name}' folder.", created_files


def run_cli(input_dir: str, output_dir: str, mode: str = "notes", preserve_tempo: bool = True):
    """Executes command line batch processing with real-time console status output."""
    if not HAS_MIDO:
        print("[ERROR] Missing required library 'mido'. Please install with: pip install mido")
        sys.exit(1)

    input_dir = os.path.abspath(input_dir)
    output_dir = os.path.abspath(output_dir)

    if not os.path.exists(input_dir):
        print(f"[ERROR] Input directory '{input_dir}' does not exist.")
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    pattern_mid = os.path.join(input_dir, "**", "*.mid")
    pattern_midi = os.path.join(input_dir, "**", "*.midi")
    files = sorted(list(set(glob.glob(pattern_mid, recursive=True) + glob.glob(pattern_midi, recursive=True))))

    if not files:
        print(f"[INFO] No .mid or .midi files found in '{input_dir}'")
        return

    print("=" * 60)
    print(f"🎵 Scanned {len(files)} MIDI files in '{input_dir}'")
    print(f"📁 Output directory: '{output_dir}'")
    print(f"⚙️  Mode: {mode} | Preserve Tempo: {preserve_tempo}")
    print("=" * 60 + "\n")

    split_count = 0
    skipped_count = 0
    error_count = 0

    for idx, filepath in enumerate(files, start=1):
        rel_path = os.path.relpath(filepath, input_dir)
        success, msg, created = split_midi_tracks(
            file_path=filepath,
            output_base_dir=output_dir,
            mode=mode,
            preserve_tempo=preserve_tempo
        )

        if success:
            split_count += 1
            print(f"[{idx}/{len(files)}] [SPLIT]   {rel_path} -> {msg}")
        elif "Skipped" in msg:
            skipped_count += 1
            print(f"[{idx}/{len(files)}] [SKIPPED] {rel_path} -> {msg}")
        else:
            error_count += 1
            print(f"[{idx}/{len(files)}] [ERROR]   {rel_path} -> {msg}")

    print("\n" + "=" * 60)
    print("Summary:")
    print(f"  Total Processed : {len(files)}")
    print(f"  Split (4 Tracks): {split_count}")
    print(f"  Skipped         : {skipped_count}")
    print(f"  Errors          : {error_count}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Batch process MIDI files and split them into 4 separate track files if they have exactly 4 tracks."
    )
    parser.add_argument("-i", "--input", type=str, help="Path to input directory containing MIDI files")
    parser.add_argument("-o", "--output", type=str, help="Path to output directory to save split files")
    parser.add_argument(
        "-m", "--mode",
        choices=["total", "notes"],
        default="notes",
        help="'total' = exactly 4 total MIDI track chunks; 'notes' = exactly 4 tracks with Note events (default: notes)"
    )
    parser.add_argument(
        "--no-tempo",
        action="store_true",
        help="Disable copying global tempo and time signature meta-events into each split track"
    )

    args = parser.parse_args()

    input_dir = args.input
    output_dir = args.output

    # Prompt interactively if paths were not supplied via flags
    if not input_dir:
        input_dir = input("Enter path to MIDI folder: ").strip()
        if not input_dir:
            print("[ERROR] Input folder path is required.")
            sys.exit(1)

    if not output_dir:
        default_out = os.path.join(os.getcwd(), "Split_MIDIs")
        user_out = input(f"Enter output folder path [Default: {default_out}]: ").strip()
        output_dir = user_out if user_out else default_out

    run_cli(
        input_dir=input_dir,
        output_dir=output_dir,
        mode=args.mode,
        preserve_tempo=not args.no_tempo
    )


if __name__ == "__main__":
    main()