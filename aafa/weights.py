"""Fetch the fixed public model; never execute remote modeling code."""

import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[1]
REV = "ab04aa7067b99ee05cc82499bc64916b980a1967"
WEIGHTS = ROOT / "weights" / "contentvec" / REV


def fetch():
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    for name in ["config.json", "pytorch_model.bin"]:
        p = WEIGHTS / name
        if p.exists():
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
                tmp.replace(p)
                print("downloaded", p, p.stat().st_size, flush=True)
                break
            except OSError as e:
                last = e
                print(type(e).__name__, str(e)[:180], flush=True)
        else:
            raise RuntimeError(f"Could not fetch {name}") from last


if __name__ == "__main__":
    fetch()
