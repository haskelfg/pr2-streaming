import hashlib
import os
from pathlib import Path

import httpx

MODELS = Path("/models")
E5 = "https://huggingface.co/Xenova/multilingual-e5-small/resolve/761b726dd34fb83930e26aab4e9ac3899aa1fa78"
QWEN = "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9"
FILES = (
    (E5, "tokenizer.json", "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"),
    (E5, "onnx/model_quantized.onnx", "f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193"),
    (QWEN, "qwen2.5-1.5b-instruct-q4_k_m.gguf", "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
)


def download(client, base, remote_path, checksum):
    target = MODELS / Path(remote_path).name
    if target.exists():
        with target.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest() == checksum:
                print(f"Cached: {target.name}")
                return

    temporary = target.with_suffix(".part")
    digest = hashlib.sha256()
    print(f"Downloading: {target.name}")
    try:
        with client.stream("GET", f"{base}/{remote_path}?download=true") as response:
            response.raise_for_status()
            with temporary.open("wb") as output:
                for block in response.iter_bytes(1024 * 1024):
                    digest.update(block)
                    output.write(block)
        if digest.hexdigest() != checksum:
            raise ValueError(f"SHA-256 mismatch: {target.name}")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    MODELS.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=180) as client:
        for asset in FILES:
            download(client, *asset)
