"""Download only data files. Both the upstream revision and the content are pinned."""

import hashlib
from pathlib import Path

import requests

MODEL_DIR = Path(__file__).resolve().parent / ".models"
WEIGHTS = {
    "tokenizer.json": (
        "BAAI/bge-small-zh-v1.5/resolve/7999e1d3359715c523056ef9478215996d62a620/tokenizer.json",
        "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    ),
    "model.onnx": (
        "Xenova/bge-small-zh-v1.5/resolve/75c43b069aac4d136ba6bc1122f995fedcfd2781/onnx/model.onnx",
        "69a0b846f4f116b5e6aabf9546ea6754d02264f3211a13a1bd69b31b8040749a",
    ),
}


def check(file, digest):
    return file.is_file() and hashlib.sha256(file.read_bytes()).hexdigest() == digest


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    for name, (suffix, digest) in WEIGHTS.items():
        dest = MODEL_DIR / name
        if check(dest, digest):
            continue
        tmp = dest.with_suffix(".partial")
        with requests.get("https://huggingface.co/" + suffix, stream=True, timeout=80) as r:
            r.raise_for_status()
            with tmp.open("wb") as handle:
                for part in r.iter_content(1024 * 512):
                    handle.write(part)
        if not check(tmp, digest):
            raise ValueError(f"{name} failed SHA-256 verification")
        tmp.replace(dest)
        print(name, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    main()
