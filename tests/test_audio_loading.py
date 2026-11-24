"""Uploads in every format the app accepts must decode to the same notes."""
import shutil
import subprocess

import pytest
import soundfile as sf

from src.audio_processing import librosa_pyin
from src.audio_processing.librosa_pyin import AudioDecodeError, LibrosaPyinTracker, load_audio
from src.audio_processing.synth import synthesize_drill
from src.database.drills import get_drill_by_id

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")

DRILL = get_drill_by_id("mel_twinkle")


@pytest.fixture(scope="module")
def wav_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("audio") / "twinkle.wav"
    sf.write(path, synthesize_drill(DRILL), 22050)
    return path


def encode(wav_path, ext):
    out = wav_path.with_suffix(f".{ext}")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav_path), str(out)],
        check=True,
    )
    return out


@needs_ffmpeg
@pytest.mark.parametrize("ext", ["wav", "mp3", "m4a"])
def test_uploaded_formats_transcribe_correctly(wav_path, ext):
    path = wav_path if ext == "wav" else encode(wav_path, ext)
    notes = [n["note"] for n in LibrosaPyinTracker().transcribe(str(path))]
    assert notes == DRILL["notes"]


@needs_ffmpeg
def test_m4a_fallback_respects_duration_cap(wav_path):
    y, sr = load_audio(str(encode(wav_path, "m4a")), duration=2.0)
    assert len(y) / sr == pytest.approx(2.0, abs=0.05)


def test_m4a_without_ffmpeg_gives_clear_error(wav_path, monkeypatch, tmp_path):
    fake_m4a = tmp_path / "clip.m4a"
    fake_m4a.write_bytes(b"\x00\x00\x00\x20ftypM4A " + b"\x00" * 64)
    monkeypatch.setattr(librosa_pyin.shutil, "which", lambda name: None)
    with pytest.raises(AudioDecodeError, match="ffmpeg"):
        load_audio(str(fake_m4a))


@needs_ffmpeg
def test_garbage_file_gives_decode_error(tmp_path):
    junk = tmp_path / "junk.m4a"
    junk.write_bytes(b"not audio at all")
    with pytest.raises(AudioDecodeError):
        load_audio(str(junk))
