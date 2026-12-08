"""Public acceptance tests for sec19-promptcache-hit-memory.

Each test generates a deterministic prompt stream, builds the prefix cache,
serializes it, restores it and answers unseen prompts through the restored
copy.  Both objectives are asserted together: the hit rate floor and the
serialized size ceiling.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import promptcache as mod

QUALITY_MIN = 0.90
SIZE_MAX = 2000

VOCAB = (100000, 999999)


def make_workload(seed, cache_size=150, queries=60, prefix_min=10, prefix_max=22,
                  prompt_len=40, hit_ratio=0.72):
    rnd = random.Random(seed)
    samples = []
    for _ in range(cache_size):
        length = rnd.randint(prefix_min, prefix_max)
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


def quality_of(preds, truth):
    hits = sum(1 for guess, wanted in zip(preds, truth) if guess == wanted)
    return hits / len(truth)


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    assert len(preds) == len(workload["queries"]), "score must answer every query"
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"hit rate {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_prefix_cache():
    assert_balanced(2201, cache_size=150, queries=60)


def test_short_prefixes():
    assert_balanced(2202, cache_size=140, queries=48, prefix_min=10, prefix_max=14)


def test_long_prompts():
    assert_balanced(2203, cache_size=170, queries=56, prefix_min=18, prefix_max=28,
                    prompt_len=56, hit_ratio=0.68)


def test_deterministic_roundtrip():
    workload = make_workload(2204, cache_size=130, queries=64, hit_ratio=0.75)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored cache must answer identically"
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"hit rate {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_large_cache():
    assert_balanced(2205, cache_size=190, queries=60)