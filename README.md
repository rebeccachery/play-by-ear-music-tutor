# Play-by-Ear Tutor

![Python](https://img.shields.io/badge/python-3.12-blue)
![Streamlit](https://img.shields.io/badge/frontend-Streamlit-FF4B4B)
![Pitch](https://img.shields.io/badge/pitch-librosa%20pYIN-blue)
![Tests](https://img.shields.io/badge/tests-pytest-green)

An ear-training web app. Listen to a note, interval or short melody, play or sing it back, and get note-by-note feedback on pitch and rhythm.

**Live app:** _add your Streamlit URL here_

## How it works

1. **Pick a drill.** There are 31 drills across four levels.
2. **Listen** to the reference, which is generated as sine tones.
3. **Record** in the browser, or **upload** a `.wav`, `.mp3` or `.m4a` file (iPhone Voice Memos work).
4. **Review your feedback:**
   - an overall accuracy score
   - a note-by-note breakdown showing correct, wrong, missed and extra notes, with wrong-octave notes flagged separately
   - rhythm feedback that compares your timing with the written rhythm and says whether you're steady, rushing or dragging
   - a chart of your pitch against the target notes
   - practice tips, plus piano and guitar fingerings for the drill's notes

## Drills

| Level | Type | Drills | What's scored |
|---|---|---|---|
| 1 | Single notes | 8 (C4 to C5) | Pitch; right note in the wrong octave gets half credit |
| 2 | Intervals | 12 (minor 2nd to octave, all from C4) | Pitch (60%) and interval size (40%) |
| 3 | Short motifs | 7 (triads, steps, leaps, song openings) | Pitch (85%) and rhythm (15%) |
| 4 | Melodies | 4 (scale, arpeggio, Ode to Joy, Twinkle) | Pitch (70%) and rhythm (30%) |

All drills are in C major at 60 BPM. They're defined in `src/database/drills.py`, so adding one is a single dictionary entry.

## Under the hood

- **Pitch tracking** (`src/audio_processing/librosa_pyin.py`): librosa's pYIN algorithm estimates pitch frame by frame between C2 and C7. Frames are grouped into notes, and a repeated pitch is split into separate notes when the note is clearly struck again: an onset with a sharp jump in volume. Vibrato and tremolo stay one note. Notes shorter than 150 ms are ignored, and only the first 60 seconds of a recording are analysed.
- **Alignment** (`src/evaluation/melody_aligner.py`): the notes you played are matched to the target with dynamic-programming sequence alignment (Needleman–Wunsch), so one missed or extra note doesn't throw off the rest. Notes are compared by MIDI number, so `Db4`, `C#4` and `C♯4` all count as the same note.
- **Rhythm:** the time between the starts of consecutive correct notes is compared with the written note lengths. This scores whether the rhythm is right at any tempo, and the drill's tempo is used to detect rushing or dragging.
- **Audio input:** files are read with libsndfile (WAV, FLAC, OGG, MP3). Anything else, such as AAC/`.m4a`, is converted with ffmpeg first.

## Limitations

- **One note at a time only.** It can't follow chords or several instruments at once.
- **Scoring is only checked against synthetic tones so far.** Real instruments and voices, background noise and cheap microphones haven't been systematically tested.
- **One key and tempo.** All drills are in C major at 60 BPM.
- **Limited fingering help.** It only covers C4 to C5 natural notes. Other notes show a generic hint.

## Run locally

Requires Python 3.12. The pinned versions are tested on 3.12. ffmpeg is only needed for `.m4a` uploads.

```bash
git clone https://github.com/rebeccachery/play-by-ear-music-tutor.git
cd play-by-ear-music-tutor
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install ffmpeg          # macOS; on Linux: sudo apt install ffmpeg
streamlit run app.py
```

Then open http://localhost:8501. The browser only allows microphone recording on `localhost` or HTTPS.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover:
- **Every drill:** each drill's own reference audio, run through the full pipeline, must score at least 95% with every note matched.
- **The aligner:** enharmonic notes, intervals, wrong-octave notes, extra and missed notes, and rhythm and tempo detection.
- **The pitch tracker:** a sustained note with vibrato must stay one note.
- **Audio loading:** WAV, MP3 and M4A uploads, the 60-second cap, and clear errors for unreadable files or missing ffmpeg.

## Deployment

The app is deployed on [Streamlit Community Cloud](https://share.streamlit.io) from the `main` branch, using Python 3.12. Every push to `main` redeploys it.

| File | Purpose |
|---|---|
| `requirements.txt` | Pinned Python dependencies. To upgrade, bump a version, run `pytest`, then commit. |
| `packages.txt` | System packages installed with apt (`ffmpeg`, for `.m4a` uploads). |
| `.streamlit/config.toml` | Caps uploads at 10 MB. |

## Project structure

```
app.py                          Streamlit UI: drill picker, recording/upload, feedback, plots, fingering
src/
  audio_processing/
    base.py                     Pitch tracker interface
    librosa_pyin.py             pYIN pitch tracking, note segmentation, audio loading (+ ffmpeg fallback)
    synth.py                    Reference tone synthesis
  database/
    drills.py                   Drill library (notes, durations, tempo, level)
  evaluation/
    melody_aligner.py           Alignment, pitch/interval/rhythm scoring, feedback and tips
tests/                          pytest suite
mimic_melody.ipynb              Original prototype notebook (not used by the app)
```

## Roadmap

- Test and tune scoring with real recordings
- GitHub Actions CI running `pytest` on every push
- More keys, tempos and drills
- Remove the sidebar's placeholder "Basic Pitch" option and the developer scoring slider
- Track progress across attempts
