"""Train a small digit classifier from scratch. No training code runs in the browser."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip"
SPLITS = {
    "optdigits.tra": (3823, "e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd"),
    "optdigits.tes": (1797, "6ebb3d2fee246a4e99363262ddf8a00a3c41bee6014c373ed9d9216ba7f651b8"),
}
SEED = 2711
EPOCHS = 50
WIDTH = 96
BATCH = 96


def read_split(archive, name):
    """Read one known member without extracting the archive."""
    size, digest = SPLITS[name]
    if archive.getinfo(name).file_size > 1_000_000:
        raise ValueError("Unexpected file size")
    data = archive.read(name)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Dataset mismatch for {name}")
    rows = np.loadtxt(io.BytesIO(data), delimiter=",", dtype=np.int16)
    if rows.shape != (size, 65) or rows.min() < 0 or rows.max() > 16 or rows[:, -1].max() > 9:
        raise ValueError("Invalid UCI digit data")
    return rows[:, :64] / 16.0, rows[:, -1]


def init(rng, width=WIDTH):
    return [
        rng.normal(0, np.sqrt(2 / 64), (64, width)),
        np.zeros(width),
        rng.normal(0, np.sqrt(2 / width), (width, 10)),
        np.zeros(10),
    ]


def forward(x, weights):
    w1, b1, w2, b2 = weights
    hidden = np.maximum(0, x @ w1 + b1)
    logits = hidden @ w2 + b2
    scores = np.exp(logits - logits.max(axis=1, keepdims=True))
    return hidden, scores / scores.sum(axis=1, keepdims=True)


def gradients(x, labels, weights):
    """Differentiate mean softmax cross-entropy through the two dense layers."""
    hidden, error = forward(x, weights)
    error[np.arange(len(labels)), labels] -= 1
    error /= len(labels)
    dh = (error @ weights[2].T) * (hidden > 0)
    return [x.T @ dh, dh.sum(axis=0), hidden.T @ error, error.sum(axis=0)]


def fit(x, y):
    rng = np.random.default_rng(SEED)
    weights = init(rng)
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    step = 0
    for epoch in range(EPOCHS):
        lr = 0.004 if epoch < 35 else 0.001
        order = rng.permutation(len(y))
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            # Pixel and contrast jitter affect training data only.
            batch = x[idx] * rng.uniform(0.78, 1.20, (len(idx), 1))
            batch = np.clip(batch + rng.normal(0, 0.045, batch.shape), 0, 1)
            step += 1
            for i, g in enumerate(gradients(batch, y[idx], weights)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                mean = m[i] / (1 - 0.9 ** step)
                variance = v[i] / (1 - 0.999 ** step)
                weights[i] -= lr * mean / (np.sqrt(variance) + 1e-8)
    # Evaluate exactly what the web app loads.
    return [w.round(6) for w in weights]


def report(labels, predicted):
    matrix = np.zeros((10, 10), dtype=int)
    np.add.at(matrix, (labels, predicted), 1)
    tp = matrix.diagonal()
    f1 = 2 * tp / np.maximum(1, matrix.sum(0) + matrix.sum(1))
    return {
        "count": int(matrix.sum()),
        "correct": int(tp.sum()),
        "accuracy": round(float(tp.sum() / matrix.sum()), 6),
        "macroF1": round(float(f1.mean()), 6),
        "confusion": matrix.tolist(),
    }


def train(archive, dest):
    x, y = read_split(archive, "optdigits.tra")
    weights = fit(x, y)
    centroids = np.stack([x[y == d].mean(0) for d in range(10)])
    # The official test split contains different writers. No fitting below this point.
    test_x, test_y = read_split(archive, "optdigits.tes")
    nearest = ((test_x[:, None, :] - centroids) ** 2).sum(axis=2).argmin(axis=1)
    pred = forward(test_x, weights)[1].argmax(axis=1)
    results = {
        "trainCount": len(y), "seed": SEED, "epochs": EPOCHS,
        "nearestCentroid": report(test_y, nearest), "network": report(test_y, pred),
    }
    model = {key: w.tolist() for key, w in zip(("w1", "b1", "w2", "b2"), weights)}
    # One base-17 character per cell keeps the interactive test set small.
    alphabet = "0123456789abcdefg"
    digits = [str(label) + "".join(alphabet[int(cell)] for cell in row)
              for label, row in zip(test_y, test_x * 16)]
    dest.mkdir(parents=True, exist_ok=True)
    for name, data in [("model", model), ("digits", digits), ("metrics", results)]:
        path = dest / f"{name}.json"
        path.write_text(json.dumps(data, separators=(",", ":")) + "\n", encoding="utf-8")
    for key in ("nearestCentroid", "network"):
        r = results[key]
        print(f"{key}: {r['correct']}/{r['count']} ({r['accuracy']:.2%}), macro F1 {r['macroF1']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Existing UCI ZIP for offline training")
    parser.add_argument("--out", type=Path, default=ROOT / "docs")
    args = parser.parse_args()
    if args.archive:
        source = args.archive
    else:
        with urlopen(URL, timeout=35) as response:
            source = io.BytesIO(response.read(2_000_000))
    with ZipFile(source) as archive:
        train(archive, args.out)


if __name__ == "__main__":
    main()
