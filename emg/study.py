"""Four gesture commands from 250 ms EMG envelopes."""

from collections import deque
from pathlib import Path
import hashlib
import zipfile
from urllib.request import urlretrieve

import numpy as np

ROOT = Path(__file__).resolve().parent
LABELS = ("Open", "Power", "Pinch", "Tripod")
METHODS = ("Threshold", "Classifier", "Adaptive")
URL = "https://archive.ics.uci.edu/static/public/481/emg+data+for+gestures.zip"


def recordings():
    path = ROOT / "gestures.zip"
    if not path.exists():
        urlretrieve(URL, path)
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "e82247b6478e5a1c5ad621c1f2cc1bb878547c51f01f4e6226abb2a4819ce4ee"
    ):
        raise ValueError("Unexpected UCI archive. Check the download.")
    with zipfile.ZipFile(path) as archive:
        for subject in range(1, 37):
            files = sorted(
                f
                for f in archive.namelist()
                if f"/{subject:02}/" in f and f.endswith(".txt")
            )
            train, test = [windows(archive.read(f)) for f in files]
            yield subject, train, test


def windows(raw):
    if len(raw.rsplit(b"\n", 1)[-1].split()) not in (0, 10):
        raw = raw.rsplit(b"\n", 1)[0]
    rows = np.fromstring(raw.split(b"\n", 1)[1], sep=" ").reshape(-1, 10)
    bounds = np.searchsorted(rows[:, 0], np.arange(0, rows[-1, 0] + 1, 250))
    x, y = [], []
    for a, b in zip(bounds, bounds[1:]):
        label = rows[a, -1]
        if b - a >= 20 and 1 <= label <= 4 and np.all(rows[a:b, -1] == label):
            x.append(np.sqrt(np.mean(rows[a:b, 1:9] ** 2, axis=0)))
            y.append(int(label) - 1)
    return np.array(x), np.array(y)


def stream(x, y, seed):
    rng = np.random.default_rng(seed)
    # Two seconds per cue, each eight-second cycle has all four cues.
    labels = np.repeat(np.concatenate([rng.permutation(4) for _ in range(75)]), 8)
    ids = np.empty(len(labels), dtype=int)
    for k in range(4):
        ids[labels == k] = rng.choice(np.flatnonzero(y == k), size=600)
    return x[ids], labels


class Controller:
    def __init__(self, x, y):
        if set(y) != set(range(4)) or not np.isfinite(x).all():
            raise ValueError("Require four calibrated gestures")
        self.centers = np.array([x[y == k].mean(0) for k in range(4)])
        energy = self.centers.mean(1)
        self.order = energy.argsort()
        self.thresholds = np.convolve(energy[self.order], [0.5, 0.5], "valid")
        self.reference = energy.mean()
        if self.reference <= 0:
            raise ValueError("Empty signal")
        self.recent = deque(maxlen=240)
        self.total = 0.0
        self.gain = 1.0

    def step(self, row):
        if row.shape != self.centers.shape[1:] or not np.isfinite(row).all():
            raise ValueError("Invalid EMG envelope")
        level = float(row.mean())
        threshold = self.order[np.searchsorted(self.thresholds, level)]
        fixed = ((self.centers - row) ** 2).sum(1).argmin()
        adaptive = ((self.centers - row / self.gain) ** 2).sum(1).argmin()
        if len(self.recent) == 240:
            self.total -= self.recent.popleft()
        self.recent.append(level)
        self.total += level
        if len(self.recent) == 240:
            self.gain = max(0.3, min(1.8, self.total / (240 * self.reference)))
        return int(threshold), int(fixed), int(adaptive)


def evaluate():
    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    scores = []
    for subject, train, test in recordings():
        x, y = stream(*test, seed=subject)
        conditions = []
        for end in (1, 0.45):
            control = Controller(*train)
            signal = x * np.linspace(1, end, len(x))[:, None]
            predicted = np.array([control.step(row) for row in signal])
            conditions.append(
                (predicted == y[:, None]).reshape(10, 240, 3).mean(1) * 100
            )
            if subject == 1 and end < 1:
                np.savez(
                    out / "example.npz",
                    truth=y,
                    predicted=predicted,
                    level=signal.mean(1),
                )
        scores.append(conditions)
    scores = np.array(scores)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained", sharey=True)
    with (out / "accuracy.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["condition", "minute", *METHODS])
        for ax, title, values in zip(
            axes, ["Stable replay", "Gain falls to 45%"], scores.mean(0)
        ):
            for i, row in enumerate(values):
                w.writerow([title, i + 1, *row.round(3)])
            ax.plot(range(1, 11), values, marker="o", markersize=3)
            ax.set(
                title=title, xlabel="Replay minute", ylim=(0, 100), xticks=range(1, 11)
            )
            ax.grid(alpha=0.2)
            print(title, values[[0, -1]].round(2))
    axes[0].set_ylabel("Mean accuracy (%)")
    axes[1].legend(METHODS)
    fig.savefig(out / "accuracy.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    evaluate()
