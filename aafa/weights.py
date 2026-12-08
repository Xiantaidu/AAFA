"""Fetch the fixed public model; never execute remote modeling code."""

import hashlib
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
REV = "ab04aa7067b99ee05cc82499bc64916b980a1967"
SHA = "d8dd400e054ddf4e6be75dab5a2549db748cc99e756a097c496c099f65a4854e"
WEIGHTS = ROOT / "weights" / "contentvec" / REV


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for name in ["config.json", "pytorch_model.bin"]:
        p = WEIGHTS / name
        if p.exists() and (name == "config.json" or digest(p) == SHA):
            continue
        tmp = p.with_suffix(".part")
        last = None
        for host in [
            "https://huggingface.co",
            "https://hf-mirror.com",
            "https://huggingface.co",
        ]:
            try:
                url = f"{host}/lengyue233/content-vec-best/resolve/{REV}/{name}"
                with requests.get(
                    url,
                    params={"download": "true", "cachebust": str(time.time_ns())},
                    stream=True,
                    timeout=(15, 60),
                ) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as f:
                        for block in r.iter_content(1024**2):
                            f.write(block)
                if name.endswith(".bin") and digest(tmp) != SHA:
                    raise ValueError("Incorrect SHA-256")
                tmp.replace(p)
                print("verified", p, p.stat().st_size, flush=True)
                break
            except (OSError, ValueError) as e:
                last = e
                print(type(e).__name__, str(e)[:180], flush=True)
        else:
            raise RuntimeError(f"Could not fetch {name}") from last


if __name__ == "__main__":
    fetch()
