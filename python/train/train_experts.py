import argparse
import json
import math
import random
from pathlib import Path

DOMAINS = [
    ("python_code", "напиши код python функция сортировка калькулятор цикл список словарь модуль импорт класс объект"),
    ("mathematics", "интеграл формула калькулятор математика производная график уравнение логарифм прогрессия степень корень"),
    ("cooking", "рецепт суп печь ингредиент температура кухня вкусный солить варить жарить нарезать подавать"),
    ("space", "космос планета звезда ракета орбита астрономия комета гравитация телескоп галактика астероид"),
    ("music", "музыка нота аккорд песня ритм концерт мелодия гитара барабан гармония соло аккомпанемент"),
    ("sport", "футбол матч команда гол тренер стадион игрок турнир счет судья раунд финал"),
    ("history", "история война империя царь древний летопись битва эпоха союз договор наследник хроника"),
    ("travel", "путешествие дорога карта вокзал поезд город страна маршрут компас чемодан билет"),
]

REPEATS = 8
D = 20
EPOCHS = 80
LR = 0.1


def train_expert(idx, name, seq, experts_dir):
    vocab = sorted(set(seq.split()))
    V = len(vocab)
    stoi = {w: i for i, w in enumerate(vocab)}
    ids = [stoi[w] for w in seq.split()] * REPEATS
    N = len(ids)

    rng = random.Random(idx)
    E = [[rng.gauss(0, 0.1) for _ in range(D)] for _ in range(V)]
    W = [[rng.gauss(0, 0.1) for _ in range(D)] for _ in range(V)]
    b = [0.0] * V
    params = 2 * V * D + V

    for epoch in range(EPOCHS):
        total = 0.0
        order = list(range(N))
        rng.shuffle(order)
        for t in order:
            cur = ids[t]
            target = ids[(t + 1) % N]
            x = E[cur]
            logits = [sum(W[j][k] * x[k] for k in range(D)) + b[j] for j in range(V)]
            m = max(logits)
            ex = [math.exp(l - m) for l in logits]
            s = sum(ex)
            p = [e / s for e in ex]
            total += -math.log(p[target] + 1e-12)
            dl = p[:]
            dl[target] -= 1.0
            demb = [sum(dl[j] * W[j][k] for j in range(V)) for k in range(D)]
            for j in range(V):
                b[j] -= LR * dl[j]
                for k in range(D):
                    W[j][k] -= LR * dl[j] * x[k]
            for k in range(D):
                E[cur][k] -= LR * demb[k]
        if epoch % 20 == 0 or epoch == EPOCHS - 1:
            print(f"  expert {idx} ({name}) epoch {epoch:3d} loss {total / N:.4f}")

    fname = f"expert_{idx:02d}.json"
    with open(experts_dir / fname, "w") as f:
        json.dump({"name": name, "vocab": vocab, "d": D, "E": E, "W": W, "b": b},
                  f, ensure_ascii=False)
    return {"id": idx, "name": name, "file": f"experts/{fname}",
            "keywords": vocab, "params": params}


def main(artifacts_dir):
    artifacts_dir = Path(artifacts_dir)
    experts_dir = artifacts_dir / "experts"
    experts_dir.mkdir(parents=True, exist_ok=True)
    map_entries = []
    for idx, (name, seq) in enumerate(DOMAINS):
        entry = train_expert(idx, name, seq, experts_dir)
        map_entries.append(entry)
        print(f"expert {idx} ({name}): params={entry['params']} -> {entry['file']}")
    with open(artifacts_dir / "map.json", "w") as f:
        json.dump({"experts": map_entries}, f, ensure_ascii=False, indent=2)
    total = sum(e["params"] for e in map_entries)
    print(f"map.json: {len(map_entries)} experts, total expert params: {total}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts",
                        default=str(Path(__file__).resolve().parents[2] / "artifacts"))
    args = parser.parse_args()
    main(args.artifacts)
