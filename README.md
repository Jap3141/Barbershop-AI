# Barbershop AI tools

This folder contains four Python programs for turning barbershop tags, sheet music, and MIDI files into four-part vocal materials. Two programs create MIDI from BarbershopTags; one splits existing MIDI files into separate voice tracks.

## Choose a program

| Program | Use it when you have… | Main result |
| --- | --- | --- |
| `barbershop_tag_pipeline.py` | A tag on BarbershopTags with all four isolated learning tracks | A four-track MIDI assembled from transcribed Tenor, Lead, Bari, and Bass audio; optional MusicXML |
| `barbershop_omr_pipeline.py` | A BarbershopTags entry with sheet music available | MusicXML and MIDI created by recognizing the sheet music image (OMR) |
| `barbershop_omr_interactive_menu.py` | The same OMR task, using the earlier OMR script | MusicXML and MIDI; it uses command-line options, despite “interactive_menu” in its filename |
| `midi_4_track_splitter.py` | An existing MIDI with four voice tracks | Four separate MIDI files, one per track |

The two OMR scripts are almost identical. `barbershop_omr_pipeline.py` also supports processing an inclusive range of tag IDs with `--id-range`; the `interactive_menu` version does not.

## Setup

Use Python 3.9 or newer. Run commands from the folder containing the scripts. On Windows, open PowerShell in that folder; on macOS or Linux, open a terminal there.

It is recommended to use a virtual environment:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the dependencies for the program you plan to run:

```bash
# Audio learning-track transcription
python -m pip install requests basic-pitch pretty_midi music21 librosa soundfile

# Sheet-music OMR pipeline
python -m pip install requests pillow opencv-python numpy music21
# Install at least one OMR engine as well; see the OMR section below.

# MIDI splitter
python -m pip install mido

# Model-based arranger (run.py)
python -m pip install torch numpy pretty_midi
```

You only need the packages for your chosen program. OMR engines are separate tools and may have their own system requirements. The scripts support `oemer`, `homr`, `audiveris`, or a `multi` fallback chain; follow the selected engine's current installation instructions. `audiveris` is a separate desktop/command-line application, not just a Python package. The `mock` engine creates a sample score for testing and is not a transcription of the song.

## 1. Transcribe learning tracks to MIDI

Run `barbershop_tag_pipeline.py` to search BarbershopTags, download the isolated part recordings, transcribe them one at a time, and merge them into one multitrack MIDI. All four learning tracks must be available for a tag to be processed.

```powershell
python barbershop_tag_pipeline.py --query "love" --n 5 --outdir .\barbershop_out
```

Search a collection and also request MusicXML:

```powershell
python barbershop_tag_pipeline.py --collection classic --n 20 --musicxml --outdir .\barbershop_out
```

Useful options:

- `--query "WORDS"`: search by title or arranger.
- `--collection NAME`: limit to a collection such as `classic`, `easytags`, or `100`.
- `--n NUMBER`: maximum number of search results (default: 5).
- `--start NUMBER`: 1-based result offset (default: 1).
- `--outdir PATH`: destination folder (default: `./barbershop_out`).
- `--musicxml`: also try to export MusicXML from the merged MIDI.

Each successful tag gets its own subfolder containing downloaded MP3s, intermediate files, and the merged MIDI. The MusicXML export depends on `music21` being able to convert the MIDI. Audio transcription is an estimate; check the notes in a notation editor or DAW before treating them as final.

## 2. Create MIDI and MusicXML from sheet music (OMR)

OMR means optical music recognition: the script downloads a sheet-music image, prepares it, sends it to an OMR engine, then uses `music21` to standardize the result as four parts. Use `barbershop_omr_pipeline.py` for the newer command set.

Search for a tag:

```powershell
python barbershop_omr_pipeline.py --query "some song title" --n 1 --outdir .\omr_results
```

Process a known tag ID:

```powershell
python barbershop_omr_pipeline.py --id 12345 --engine multi --outdir .\omr_results
```

Process tag IDs 100 through 110, inclusive:

```powershell
python barbershop_omr_pipeline.py --id-range 100-110 --range-delay 1 --outdir .\omr_results
```

You can use `:` instead of `-` in an ID range, for example `--id-range 100:110`. The pipeline processes each ID in sequence and skips IDs that do not exist.

Choose an engine with `--engine multi|oemer|homr|audiveris|mock` (default: `multi`). The multi engine tries the available engines in sequence. For a quick output-format test that does not recognize the actual sheet music, use:

```powershell
python barbershop_omr_pipeline.py --id 12345 --engine mock --outdir .\omr_test
```

Other options include `--n NUMBER` for query results, `--timeout SECONDS` (default: 300), `--no-use-tf` to select the alternate oemer backend, and `--verbose` for extra logs. The OMR script may patch a known `oemer` package bug in the installed environment when it detects it.

Results are saved under the output folder. Each tag has a folder with downloaded and preprocessed images, raw OMR output, and final `.musicxml` and `.mid` files. A copy of each final MIDI is also placed in `omr_results/midi_files` (or the corresponding `midi_files` folder under your chosen output directory).

To use the earlier OMR script, replace `barbershop_omr_pipeline.py` in a command with `barbershop_omr_interactive_menu.py`. It accepts `--query` or `--id` and the common OMR options, but does not implement `--id-range`.

## 3. Split an existing four-part MIDI

`midi_4_track_splitter.py` searches the input directory and its subfolders for `.mid` and `.midi` files. It splits files that contain exactly four qualifying tracks.

```powershell
python midi_4_track_splitter.py --input .\midi_in --output .\Split_MIDIs
```

By default, `--mode notes` counts only tracks that contain note-on events. If exactly four tracks contain notes, the script extracts those tracks in their existing order and labels them tenor, lead, baritone, and bass. These labels are assigned by track order; the script does not identify the sung voice by pitch.

Use `--mode total` when the MIDI has exactly four total track chunks and you want those four chunks extracted:

```powershell
python midi_4_track_splitter.py -i .\midi_in -o .\Split_MIDIs --mode total
```

Tempo and time-signature information from track 0 is copied into each output by default. To omit those global timing events, add `--no-tempo`. If you leave out `--input` or `--output`, the program asks for the folder paths interactively.

For each accepted source, the splitter creates a folder named after the MIDI file with `_4Part` appended. It writes four files with `_tenor`, `_lead`, `_baritone`, and `_bass` suffixes. Files that do not meet the selected four-track rule are skipped.

## 4. Generate harmony with the trained arranger (`run.py`)

`run.py` takes a MIDI file whose **first instrument track is the lead**, uses the trained models to generate bass, tenor, and baritone, then writes a four-track MIDI file.

Before running it:

1. Keep `run.py` in the project root, with the Python modules under `src/` (`src/infer.py`, `src/ingest.py`, `src/preprocess.py`, and the model code). The script imports them as `src.*`.
2. Install the arranger dependencies: `python -m pip install torch numpy pretty_midi`.
3. Train the bass, tenor, and baritone models, and make sure these checkpoint files exist relative to the project root:

   ```text
   checkpoints/bass/epoch_50.pt
   checkpoints/tenor/epoch_50.pt
   checkpoints/baritone/epoch_50.pt
   ```

   `VoiceArrangerAPI` loads exactly these `epoch_50.pt` files. If one is missing, it prints a warning and continues with that model's random initial weights, which will not produce trained results.
4. Open `run.py` and change the `midi_path` assignment near the top to your input MIDI. For a Windows path, use a raw string:

   ```python
   midi_path = r"C:\Users\YourName\Music\lead.mid"
   ```

Then, from the project root, run:

```powershell
python run.py
```

The output filename is currently hard-coded as `brightly_beams1.mid` and is saved in the current working directory (normally the project root). Change the `output_midi.write(...)` line in `run.py` to choose another name. The final print message currently says `generated_barbershop.mid`; that message does not match the actual output filename. The script uses the first instrument in the input MIDI and does not prompt for a file or output name.

## Typical workflows

**Prefer audio learning tracks:** run `barbershop_tag_pipeline.py`. It transcribes one isolated voice recording at a time and combines the four parts into one MIDI.

**Start from sheet music:** run `barbershop_omr_pipeline.py`. OMR can misread notes, so review the MusicXML/MIDI output.

**Already have a multitrack MIDI:** run `midi_4_track_splitter.py` to create one MIDI per track.

**Have a lead MIDI and trained voice models:** edit the input path in `run.py`, then run it from the project root to generate the other three parts.

## Troubleshooting

- **`ModuleNotFoundError`:** activate the virtual environment and install the dependencies for that script.
- **`oemer`, `homr`, or `audiveris` not found:** install that OMR engine and confirm it is available to your terminal. Or try another installed engine with `--engine`.
- **No tags or no outputs:** the tag may not have the requested sheet music or all four learning tracks, or the search may not match a result. Check the program's messages and try a tag ID.
- **Splitter skips a MIDI:** inspect the number of total tracks and tracks containing notes; choose `--mode total` or `--mode notes` to match the file's structure.
- **Poor notes in generated files:** both OMR and audio transcription can make errors. Review and correct the score in a notation editor or DAW.

For command-specific help, run:

```powershell
python barbershop_tag_pipeline.py --help
python barbershop_omr_pipeline.py --help
python midi_4_track_splitter.py --help
```
