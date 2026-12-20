import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from python.moe.model import MoEModel

EPOCHS = 20
LR = 0.1


<<<<<<< HEAD
=======
def extract_text(record, text_key):
    """Extract text from a record.

    Supports:
      - flat string field record[text_key]
      - messages list: [{"role": ..., "content": ...}, ...]
      - list of strings
    Falls back to record["messages"] / record["text"] if text_key is missing/empty.
    """
    candidates = []
    if text_key in record:
        candidates.append(record[text_key])
    for key in ("messages", "text"):
        if key != text_key and key in record:
            candidates.append(record[key])

    for val in candidates:
        if isinstance(val, str) and val.strip():
            return val
        if isinstance(val, list):
            parts = []
            for item in val:
                if isinstance(item, dict):
                    content = item.get("content", "")
                    if content:
                        parts.append(content)
                elif isinstance(item, str):
                    parts.append(item)
            joined = " ".join(parts)
            if joined.strip():
                return joined
    return ""


>>>>>>> e70e4eb (Active work)
def load_positions(dataset_dir, model):
    registry = json.loads((dataset_dir / "registry.json").read_text(encoding="utf-8"))
    text_key = registry.get("text_key", "text")
    positions = []
    shuffle = False
    for entry in registry["datasets"]:
        settings = entry.get("settings", {})
        repeat = int(settings.get("repeat", 1))
        max_tokens = settings.get("max_tokens")
        weight = float(settings.get("weight", 1.0))
        shuffle = shuffle or bool(settings.get("shuffle", False))
        path = dataset_dir / entry["path"]
<<<<<<< HEAD
=======
        if not path.exists():
            print(f"  skip missing dataset: {path}")
            continue
>>>>>>> e70e4eb (Active work)
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
<<<<<<< HEAD
                tokens = MoEModel.normalize(record[text_key]).split()
=======
                raw_text = extract_text(record, text_key)
                if not raw_text:
                    continue
                tokens = MoEModel.normalize(raw_text).split()
>>>>>>> e70e4eb (Active work)
                if max_tokens is not None:
                    tokens = tokens[:int(max_tokens)]
                ids = [model.gidx[w] for w in tokens if w in model.gidx]
                if len(ids) < 2:
                    continue
<<<<<<< HEAD
                scale = 1.0 / max(1, len(tokens))
                shard = [
                    (ids, ids[t], ids[t + 1], weight, scale)
=======
                # features = tokens up to position t (inclusive), no future leakage
                shard = [
                    (ids, t, ids[t], ids[t + 1], weight)
>>>>>>> e70e4eb (Active work)
                    for t in range(len(ids) - 1)
                ]
                for _ in range(repeat):
                    positions.extend(shard)
    return positions, shuffle


def main(artifacts_dir):
    artifacts_dir = Path(artifacts_dir)
    model_path = artifacts_dir / "moe_model.json"
    if not model_path.exists():
<<<<<<< HEAD
        raise SystemExit("Run `python3 main.py convert` first.")
=======
        raise SystemExit(
            "Run `python3 train_experts.py` and `python3 convert_to_single.py` first "
            "(or `python3 main.py convert`) to build moe_model.json."
        )
>>>>>>> e70e4eb (Active work)
    model = MoEModel(model_path)
    positions, shuffle = load_positions(ROOT / "dataset", model)
    if not positions:
        raise SystemExit("No training positions found in dataset/.")

    R = len(model.experts)
    V = len(model.global_vocab)
    rng = random.Random(42)
    W = [[0.0] * V for _ in range(R)]
    b = [0.0] * R
    cache = {}

    def probs_for(r, cur):
        key = (r, cur)
        if key not in cache:
            cache[key] = model.expert_probs(model.experts[r], model.global_vocab[cur])
        return cache[key]

    for epoch in range(EPOCHS):
        if shuffle:
            rng.shuffle(positions)
        total_loss = 0.0
        total_weight = 0.0
<<<<<<< HEAD
        for features, cur, target, weight, scale in positions:
=======
        for features, t, cur, target, weight in positions:
            scale = 1.0 / max(1, t + 1)
>>>>>>> e70e4eb (Active work)
            cur_word = model.global_vocab[cur]
            target_word = model.global_vocab[target]
            participating = [
                r for r in range(R)
                if cur_word in model.experts[r]["stoi"]
            ]
            if len(participating) < 2:
                continue
            qs = []
            for r in participating:
                exp = model.experts[r]
                if target_word in exp["stoi"]:
                    probs = probs_for(r, cur)
                    qs.append(probs[exp["stoi"][target_word]])
                else:
                    qs.append(0.0)
            logits = []
            for r in participating:
                logit = b[r]
<<<<<<< HEAD
                for j in features:
                    logit += W[r][j] * scale
=======
                for idx in range(t + 1):
                    logit += W[r][features[idx]] * scale
>>>>>>> e70e4eb (Active work)
                logits.append(logit)
            m = max(logits)
            ex = [math.exp(x - m) for x in logits]
            s = sum(ex)
            beta = [x / s for x in ex]
            p_target = sum(beta[i] * qs[i] for i in range(len(participating)))
            p_target = max(p_target, 1e-12)
            total_loss += weight * (-math.log(p_target))
            total_weight += weight
            gs = [-q / p_target for q in qs]
            avg = sum(beta[i] * gs[i] for i in range(len(participating)))
            for i, r in enumerate(participating):
                dlogit = weight * beta[i] * (gs[i] - avg)
                b[r] -= LR * dlogit
<<<<<<< HEAD
                for j in features:
                    W[r][j] -= LR * dlogit * scale
=======
                for idx in range(t + 1):
                    W[r][features[idx]] -= LR * dlogit * scale
>>>>>>> e70e4eb (Active work)
        if total_weight:
            print(f"router epoch {epoch:3d} loss {total_loss / total_weight:.4f}")
        else:
            print(f"router epoch {epoch:3d}: no overlapping expert positions")

    with model_path.open(encoding="utf-8") as f:
        data = json.load(f)
    data["format"] = "tiny-moe-v2"
    data["router"] = {
        "type": "linear_softmax",
        "temperature": 1.0,
        "experts": data["router"]["experts"],
        "features": "prompt_bag_of_words",
        "vocab": model.global_vocab,
        "W": W,
        "b": b,
    }
    with model_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    params = R * V + R
    print(f"Saved learned router -> {model_path}")
    print(f"  router params: {params} ({R} experts × {V} vocab + biases)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    args = parser.parse_args()
    main(args.artifacts)
