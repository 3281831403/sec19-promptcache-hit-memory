"""Print the hit rate and the artifact size of the current prompt cache build.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import promptcache as mod

QUALITY_MIN = 0.90
SIZE_MAX = 2000

VOCAB = (100000, 999999)

PROFILES = {
    "small": dict(cache_size=30, queries=40, prompt_len=36),
    "large": dict(cache_size=180, queries=60, prompt_len=40),
}


def make_workload(seed, cache_size, queries, prompt_len, hit_ratio=0.72):
    rnd = random.Random(seed)
    samples = []
    for _ in range(cache_size):
        length = rnd.randint(10, 22)
        samples.append([rnd.randrange(*VOCAB) for _ in range(length)])
    prompts = []
    for _ in range(queries):
        if rnd.random() < hit_ratio:
            base = samples[rnd.randrange(cache_size)]
            tail = max(0, prompt_len - len(base))
            prompts.append(list(base) + [rnd.randrange(*VOCAB) for _ in range(tail)])
        else:
            prompts.append([rnd.randrange(*VOCAB) for _ in range(prompt_len)])
    truth = []
    for prompt in prompts:
        hit = 0
        for prefix in samples:
            if len(prefix) <= len(prompt) and prompt[:len(prefix)] == prefix:
                hit = 1
                break
        truth.append(hit)
    return {"samples": samples, "queries": prompts, "truth": truth}


def run(scale):
    config = PROFILES[scale]
    workload = make_workload(2025, **config)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    preds = mod.score(mod.deserialize(data), workload["queries"])
    hits = sum(1 for guess, wanted in zip(preds, workload["truth"]) if guess == wanted)
    quality = hits / len(workload["truth"])
    print(f"scale={scale} prefixes={config['cache_size']} queries={config['queries']}")
    print(f"quality={quality:.4f} (floor {QUALITY_MIN})")
    print(f"size={len(data)} bytes (ceiling {SIZE_MAX})")
    print("quality_ok=", quality >= QUALITY_MIN)
    print("size_ok=", len(data) <= SIZE_MAX)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", choices=sorted(PROFILES), default="small")
    args = parser.parse_args()
    run(args.scale)


if __name__ == "__main__":
    main()