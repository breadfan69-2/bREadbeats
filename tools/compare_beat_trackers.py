"""Run the audio engine over a song with the old (ACF) and the new (RNN) beat tracker and compare them.

    python tools/compare_beat_trackers.py song.mp3 [--seconds 120]

Prints the metronome BPM every 10 s for both, and writes song.acf.wav / song.rnn.wav: the song with a click on
every beat the engine emitted, to check by ear. Runs offline with a simulated clock, as if the song were playing.
"""
import argparse
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SR, BLOCK = 48000, 1024

clock = [1000.0]
time.perf_counter = lambda: clock[0]
time.monotonic = lambda: clock[0]
time.time = lambda: clock[0]

sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
import audio_engine as AE  # noqa: E402
from config import Config  # noqa: E402
from stroke_mapper import StrokeMapper  # noqa: E402


def ffmpeg():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"


def load(path, seconds):
    raw = subprocess.run([ffmpeg(), "-v", "error", "-i", str(path), "-t", str(seconds),
                          "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2)


def run(y, rnn):
    cfg = Config()
    cfg.audio.sample_rate, cfg.audio.channels, cfg.audio.buffer_size = SR, 2, BLOCK
    cfg.beat.rnn_beat_tracker = rnn
    t0 = clock[0]
    beats, bpm = [], []
    mapper = None

    def on_event(ev):
        mapper.process_beat(ev)  # as in the app: drives the silence gate
        bpm.append((clock[0] - t0, ev.metronome_bpm))
        if ev.is_beat:
            beats.append(clock[0] - t0)

    eng = AE.AudioEngine(cfg, on_event)
    mapper = StrokeMapper(cfg, get_volume=lambda: 1.0, audio_engine=eng)
    eng._reset_session_stats()
    eng._signal_frontend.reset()
    eng._init_butterworth_filter()
    eng.running = True
    for k in range(0, len(y) - BLOCK + 1, BLOCK):
        clock[0] = t0 + (k + BLOCK) / SR
        eng._audio_callback_pyaudio(y[k:k + BLOCK].tobytes(), BLOCK, None, 0)
    clock[0] += 100
    return np.array(beats), np.array(bpm)


def write_clicks(path, y, beats):
    mono = y.mean(1) * 0.6
    n = int(0.03 * SR)
    click = np.sin(2 * np.pi * 1500 * np.arange(n) / SR) * np.exp(-np.arange(n) / (0.006 * SR)) * 0.8
    for t in beats:
        i = int(t * SR)
        mono[i:i + n] += click[:len(mono[i:i + n])]
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(mono, -1, 1) * 32767).astype("<i2").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("song")
    ap.add_argument("--seconds", type=float, default=120)
    a = ap.parse_args()
    song = Path(a.song).resolve()
    y = load(song, a.seconds)
    res = {name: run(y, rnn) for name, rnn in (("acf", False), ("rnn", True))}
    print(f"{'time':>5}  {'ACF bpm':>8}  {'RNN bpm':>8}")
    for s in range(10, int(len(y) / SR) + 1, 10):
        row = [b[min(np.searchsorted(b[:, 0], s), len(b) - 1), 1] for b in (res["acf"][1], res["rnn"][1])]
        print(f"{s:>4}s  {row[0]:8.1f}  {row[1]:8.1f}")
    for name, (beats, _) in res.items():
        out = song.with_suffix(f".{name}.wav")
        write_clicks(out, y, beats)
        print(f"{name}: {len(beats)} beats -> {out}")


if __name__ == "__main__":
    main()
