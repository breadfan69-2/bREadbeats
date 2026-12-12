"""madmom's online beat tracker (RNNBeatProcessor + DBNBeatTrackingProcessor, online=True) in plain numpy.

Port of BeatTrackerJS (web/src/{features,net,dbn,tracker}.js). Same weights (models/madmom-beats.{json,bin}, exported
from madmom by BeatTrackerJS/tools/export_madmom.py) and the same results as madmom: see test_parity.py.
Only dependency: numpy.

    bt = BeatTracker()                      # or BeatTracker(sample_rate=48000): resampled to 44.1 kHz inside
    for block in audio_blocks:              # mono float32 blocks of any length
        for t in bt.push(block):            # beat times, in seconds of audio fed so far
            ...
    bt.tempo, bt.phase, bt.activation, bt.silent

Weights: madmom's models are CC BY-NC-SA 4.0 (https://github.com/CPJKU/madmom, models/LICENSE).
"""
import json
from pathlib import Path

import numpy as np

MODELS = Path(__file__).resolve().parent / "models"

# silence gates, same values as BeatTrackerJS/web/src/tracker.js (see the measurements there)
SILENCE_ENERGY, ENERGY_ALPHA, ENERGY_GAIN = 0.02, 0.08, 18
SHAPE_WINDOW, SHAPE_MIN_FILL, SHAPE_EVERY, SHAPE_MIN = 500, 200, 25, 3.0


def _sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))  # = 1 / (1 + exp(-x)), without overflow


class Model:
    def __init__(self, path=MODELS / "madmom-beats"):
        self.cfg = json.loads(Path(f"{path}.json").read_text())
        blob = np.fromfile(f"{path}.bin", dtype="<f4")

        def arr(name):
            e = self.cfg["arrays"][name]
            a = blob[e["offset"] // 4: e["offset"] // 4 + e["count"]].astype(np.float64)
            return a.reshape(e["shape"]) if len(e.get("shape", [])) > 1 else a

        def has(name):
            return name in self.cfg["arrays"]

        c = self.cfg
        self.window = arr("window")
        starts = arr("filterbank.starts").astype(int)
        lengths = arr("filterbank.lengths").astype(int)
        w = arr("filterbank.weights")
        # sparse filterbank: (bin, band, weight) triplets -> one bincount per frame
        self.fb_bins = np.concatenate([np.arange(s, s + n) for s, n in zip(starts, lengths)])
        self.fb_bands = np.repeat(np.arange(len(starts)), lengths)
        self.fb_w = w[:len(self.fb_bins)]
        self.num_bands = c["num_bands"]

        # LSTM ensemble: every layer of the 8 nets stacked, gates in the order i, f, c, o
        gates = ("input_gate", "forget_gate", "cell", "output_gate")
        nets = c["nets"]
        self.layers = []
        for li, layer in enumerate(nets[0]["layers"]):
            if layer["type"] != "lstm":
                continue
            n = layer["size"]
            p = [f"net{ni}.layer{li}" for ni in range(len(nets))]
            peep = lambda g: np.stack([arr(f"{q}.{g}.peephole_weights") if has(f"{q}.{g}.peephole_weights")
                                       else np.zeros(n) for q in p])
            self.layers.append({
                "n": n,
                "W": np.stack([np.concatenate([arr(f"{q}.{g}.weights").reshape(-1, n) for g in gates], 1) for q in p]),
                "R": np.stack([np.concatenate([arr(f"{q}.{g}.recurrent_weights").reshape(n, n) for g in gates], 1)
                               for q in p]),
                "b": np.stack([np.concatenate([arr(f"{q}.{g}.bias") for g in gates]) for q in p]),
                "pi": peep("input_gate"), "pf": peep("forget_gate"), "po": peep("output_gate"),
                "h0": np.stack([arr(f"{q}.init") for q in p]), "c0": np.stack([arr(f"{q}.cell_init") for q in p]),
            })
        last = len(nets[0]["layers"]) - 1
        assert nets[0]["layers"][last]["type"] == "dense" and nets[0]["layers"][last]["activation"] == "sigmoid"
        self.dense_w = np.stack([arr(f"net{ni}.layer{last}.weights").reshape(-1) for ni in range(len(nets))])
        self.dense_b = np.array([arr(f"net{ni}.layer{last}.bias")[0] for ni in range(len(nets))])
        # tiny matrices: numpy's multithreaded BLAS spends more time syncing threads than computing, so the shared
        # input of layer 0 goes through einsum, and deeper layers do input + recurrent in one batched matmul
        self.W0 = self.layers[0]["W"].transpose(1, 0, 2).reshape(c["feature_size"], -1)
        for L in self.layers[1:]:
            L["WR"] = np.concatenate([L["W"], L["R"]], 1)

        # DBN: transitions in CSR by destination -> one bincount per frame
        ptr = arr("hmm.pointers").astype(int)
        self.from_states = arr("hmm.from_states").astype(int)
        self.to_states = np.repeat(np.arange(len(ptr) - 1), np.diff(ptr))
        self.probabilities = arr("hmm.probabilities")
        self.is_beat_state = arr("hmm.obs_pointers").astype(int) == 1
        self.initial = arr("hmm.initial")
        self.state_positions = arr("hmm.state_positions")


class BeatTracker:
    def __init__(self, sample_rate=44100, model=None):
        self.m = model or Model()
        c = self.m.cfg
        self.sr_in, self.sr = sample_rate, c["sample_rate"]
        self.hop, self.frame_size, self.fps = c["hop_size"], c["frame_size"], c["fps"]
        self.lam, self.max_bpm = c["dbn"]["observation_lambda"], c["dbn"]["max_bpm"]
        self.reset()

    def reset(self):
        m = self.m
        self.frame = np.zeros(self.frame_size)
        self.pending = np.zeros(0)
        self.prev_spec = None
        self.h = [L["h0"].copy() for L in m.layers]
        self.c = [L["c0"].copy() for L in m.layers]
        self.fwd = m.initial.copy()
        self.counter = 0
        self.last_beat = 0.0
        self.tempo = 0.0
        self.phase = 0.0
        self.activation = 0.0
        self.raw_beat = None
        self.energy = self._smoothed = self.shape = 0.0
        self.acts = np.zeros(SHAPE_WINDOW)
        self.act_pos = self.act_fill = 0
        self._rs_pos, self._rs_last = 0.0, 0.0  # resampler state

    @property
    def silent(self):
        return self.energy < SILENCE_ENERGY or self.shape < SHAPE_MIN

    def _resample(self, x):
        """Streaming linear interpolation sr_in -> 44.1 kHz."""
        if self.sr_in == self.sr:
            return x
        x = np.r_[self._rs_last, x]
        step = self.sr_in / self.sr
        pos = np.arange(self._rs_pos, len(x) - 1, step)
        self._rs_pos = pos[-1] + step - (len(x) - 1) if len(pos) else self._rs_pos - (len(x) - 1)
        self._rs_last = x[-1]
        return np.interp(pos, np.arange(len(x)), x)

    def push(self, samples):
        """Feeds mono samples (any length, at the sample_rate given). Returns the beat times detected (seconds)."""
        self.pending = np.r_[self.pending, self._resample(np.asarray(samples, np.float64))]
        beats = []
        while len(self.pending) >= self.hop:
            hop, self.pending = self.pending[:self.hop], self.pending[self.hop:]
            t = self.push_hop(hop)
            if t is not None:
                beats.append(t)
        return beats

    def push_hop(self, hop):
        """Exactly hop_size samples at 44.1 kHz. Returns the beat time, or None."""
        rms = float(np.sqrt(np.mean(hop * hop)))
        self._smoothed = (1 - ENERGY_ALPHA) * self._smoothed + ENERGY_ALPHA * rms
        self.energy = min(1.0, self._smoothed * ENERGY_GAIN)

        self.frame = np.r_[self.frame[self.hop:], hop]
        self.activation = self._network(self._features(self.frame))
        self.acts[self.act_pos] = self.activation
        self.act_pos = (self.act_pos + 1) % SHAPE_WINDOW
        self.act_fill = min(SHAPE_WINDOW, self.act_fill + 1)
        if self.act_pos % SHAPE_EVERY == 0:
            self._update_shape()
        # the model keeps running in silence (so it is not cold when the music returns), but emits no beats
        self.raw_beat = self._dbn(self.activation)
        return None if self.silent else self.raw_beat

    def _update_shape(self):
        n = self.act_fill
        if n < SHAPE_MIN_FILL:
            self.shape = 0.0
            return
        w = np.sort(self.acts[:n].astype(np.float32))
        self.shape = float(w[int(0.97 * n)] / max(w[int(0.5 * n)], 1e-4))

    def _features(self, frame):
        mag = np.abs(np.fft.rfft(frame * self.m.window))
        m = self.m
        bands = np.bincount(m.fb_bands, weights=mag[m.fb_bins] * m.fb_w, minlength=m.num_bands)
        spec = np.log10(1 + bands).astype(np.float32).astype(np.float64)
        diff = np.zeros_like(spec) if self.prev_spec is None else np.maximum(spec - self.prev_spec, 0)
        self.prev_spec = spec
        return np.r_[spec, diff]

    def _network(self, feats):
        m = self.m
        x = None
        for li, L in enumerate(m.layers):
            n, h, c = L["n"], self.h[li], self.c[li]
            if li == 0:
                z = np.einsum("i,ij->j", feats, m.W0).reshape(len(h), -1) + np.matmul(h[:, None], L["R"])[:, 0]
            else:
                z = np.matmul(np.concatenate([x, h], 1)[:, None], L["WR"])[:, 0]
            z += L["b"]
            i = _sigmoid(z[:, :n] + c * L["pi"])
            f = _sigmoid(z[:, n:2 * n] + c * L["pf"])
            c = np.tanh(z[:, 2 * n:3 * n]) * i + c * f
            o = _sigmoid(z[:, 3 * n:] + c * L["po"])  # the output gate sees the updated state
            x = np.tanh(c) * o
            self.h[li], self.c[li] = x, c
        return float(np.mean(_sigmoid(np.sum(x * m.dense_w, 1) + m.dense_b)))

    def _dbn(self, activation):
        m = self.m
        a = min(max(activation, 1e-9), 1 - 1e-9)
        nxt = np.bincount(m.to_states, weights=self.fwd[m.from_states] * m.probabilities, minlength=len(self.fwd))
        nxt *= np.where(m.is_beat_state, a, (1 - a) / (self.lam - 1))
        total = nxt.sum()
        self.fwd = nxt / total if total > 0 else nxt
        best = int(np.argmax(self.fwd))
        self.phase = float(m.state_positions[best])
        frame = self.counter
        self.counter += 1
        if not m.is_beat_state[best]:
            return None
        cur = frame / self.fps
        if cur < self.last_beat + 60 / self.max_bpm:  # madmom reports a beat only after the minimum interval
            return None
        self.tempo = 60 / (cur - self.last_beat)
        self.last_beat = cur
        return cur
