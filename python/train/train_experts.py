import argparse
import json
import math
from pathlib import Path

try:
    import numpy as np
except ImportError as e:
    raise SystemExit(
        f"This training script requires numpy ({e}).\n"
        "Install: python -m pip install numpy"
    )


DOMAINS = [
    ("python_code",   "напиши код python функция сортировка калькулятор цикл список словарь модуль импорт класс объект"),
    ("mathematics",   "интеграл формула калькулятор математика производная график уравнение логарифм прогрессия степень корень"),
    ("cooking",       "рецепт суп печь ингредиент температура кухня вкусный солить варить жарить нарезать подавать"),
    ("space",         "космос планета звезда ракета орбита астрономия комета гравитация телескоп галактика астероид"),
    ("music",         "музыка нота аккорд песня ритм концерт мелодия гитара барабан гармония соло аккомпанемент"),
    ("sport",         "футбол матч команда гол тренер стадион игрок турнир счет судья раунд финал"),
    ("history",       "история война империя царь древний летопись битва эпоха союз договор наследник хроника"),
    ("travel",        "путешествие дорога карта вокзал поезд город страна маршрут компас чемодан билет"),
    ("creative",      "придумай слоган название идея творчество стих рассказ девиз тост опиши короткий"),
    ("data",          "данные таблица csv jsonl корреляция выборка среднее медиана гистограмма ключ фильтр"),
    ("extraction",    "извлеки найди выдели дата email сумма имя адрес телефон время номер"),
    ("factual",       "столица сколько кто автор когда год факт планета река гора город"),
    ("general",       "привет спасибо помочь объясни короткий список шаги можешь уточни"),
    ("other",         "разное прочее другое тема запрос"),
    ("planning",      "план составь расписание подготовка проект задачи бюджет сроки"),
    ("reasoning",     "сравни почему вывод логика причина следствие важно выгоднее"),
    ("routing",       "маршрут эксперт направь переведи посчитай сократи проверь"),
    ("summarization", "сократи кратко суть вывод обобщи выдели итог"),
    ("support",       "помощь поддержка проблема не работает как нельзя восстановить"),
    ("translation",   "переведи как по-английски english translate язык значение значит"),
]

ROUTE_ALIASES = {
    "math": "mathematics",
    "code": "python_code",
    "safety": "other",
}

D = 20
EPOCHS = 80
REPEATS = 2
LR = 0.5
BATCH_SIZE = 64

ROUTER_EPOCHS = 1500
ROUTER_LR = 0.1
ROUTER_TEMP = 1.5
OOV_PENALTY = -50.0


def map_route(name, expert_names):
    mapped = ROUTE_ALIASES.get(name, name)
    return mapped if mapped in expert_names else None


def extract_user_prompt(record):
    if "messages" in record and isinstance(record["messages"], list):
        for m in record["messages"]:
            if isinstance(m, dict) and m.get("role") == "user":
                return m.get("content", "") or ""
    return record.get("prompt", "") or record.get("text", "") or ""


def extract_assistant_response(record):
    if "messages" in record and isinstance(record["messages"], list):
        for m in record["messages"]:
            if isinstance(m, dict) and m.get("role") == "assistant":
                return m.get("content", "") or ""
    return ""


def load_examples(dataset_dir):
    registry = json.loads((dataset_dir / "registry.json").read_text(encoding="utf-8"))
    name_to_id = {name: i for i, (name, _) in enumerate(DOMAINS)}
    expert_names = set(name_to_id)

    examples = []
    for entry in registry["datasets"]:
        path = dataset_dir / entry["path"]
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                prompt = extract_user_prompt(record)
                response = extract_assistant_response(record)
                if not prompt or not response:
                    continue
                route_ids = []
                for r in record.get("route") or []:
                    m = map_route(r, expert_names)
                    if m is not None and name_to_id[m] not in route_ids:
                        route_ids.append(name_to_id[m])
                if not route_ids:
                    continue
                examples.append({
                    "prompt": prompt,
                    "response": response,
                    "route_ids": route_ids,
                })
    return examples


def train_expert(idx, name, text, experts_dir):
    vocab = sorted(set(text.split()))
    V = len(vocab)
    if V < 2:
        raise ValueError(f"expert {name}: vocab too small ({V})")
    stoi = {w: i for i, w in enumerate(vocab)}
    ids = np.array([stoi[w] for w in text.split()] * REPEATS, dtype=np.int32)
    cur_ids = ids[:-1]
    nxt_ids = ids[1:]
    n_pairs = len(cur_ids)

    rng = np.random.default_rng(idx)
    E = rng.normal(0, 0.1, (V, D)).astype(np.float32)
    W = rng.normal(0, 0.1, (V, D)).astype(np.float32)
    b = np.zeros(V, dtype=np.float32)

    for epoch in range(EPOCHS):
        perm = rng.permutation(n_pairs)
        total_loss = 0.0
        for start in range(0, n_pairs, BATCH_SIZE):
            batch = perm[start:start + BATCH_SIZE]
            cur_b = cur_ids[batch]
            nxt_b = nxt_ids[batch]
            B = len(batch)

            X = E[cur_b]
            logits = X @ W.T + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            target_p = probs[np.arange(B), nxt_b]
            total_loss += -np.log(target_p + 1e-12).sum()

            grads = probs.copy()
            grads[np.arange(B), nxt_b] -= 1.0
            grads /= B

            b -= LR * grads.sum(axis=0)
            W -= LR * (grads.T @ X)
            dX = grads @ W
            np.add.at(E, cur_b, -LR * dX)

        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            avg = total_loss / max(1, n_pairs)
            print(f"  expert {idx:2d} ({name}) epoch {epoch:3d} loss {avg:.4f}")

    params = 2 * V * D + V
    fname = f"expert_{idx:02d}.json"
    with open(experts_dir / fname, "w", encoding="utf-8") as f:
        json.dump({
            "name": name, "vocab": vocab, "d": D,
            "E": E.tolist(), "W": W.tolist(), "b": b.tolist(),
        }, f, ensure_ascii=False)

    return {
        "id": idx, "name": name, "vocab": vocab, "stoi": stoi,
        "E": E, "W": W, "b": b, "d": D, "params": params,
    }


def expert_fits_batch(expert, responses):
    stoi = expert["stoi"]
    E = expert["E"]
    W = expert["W"]
    b = expert["b"]

    n_resp = len(responses)
    cur_list, nxt_list, rid_list = [], [], []
    total_pairs = np.zeros(n_resp, dtype=np.int32)

    for ri, tokens in enumerate(responses):
        if len(tokens) < 2:
            continue
        total_pairs[ri] = len(tokens) - 1
        for i in range(len(tokens) - 1):
            c, n = tokens[i], tokens[i + 1]
            if c in stoi and n in stoi:
                cur_list.append(stoi[c])
                nxt_list.append(stoi[n])
                rid_list.append(ri)

    fits = np.full(n_resp, OOV_PENALTY, dtype=np.float32)
    if not cur_list:
        return fits

    cur_arr = np.array(cur_list, dtype=np.int32)
    nxt_arr = np.array(nxt_list, dtype=np.int32)
    rid_arr = np.array(rid_list, dtype=np.int32)

    X = E[cur_arr]
    logits = X @ W.T + b
    logits -= logits.max(axis=1, keepdims=True)
    log_Z = np.log(np.exp(logits).sum(axis=1) + 1e-12)
    target_logits = logits[np.arange(len(nxt_arr)), nxt_arr]
    logp = target_logits - log_Z

    totals = np.zeros(n_resp, dtype=np.float64)
    counts = np.zeros(n_resp, dtype=np.int64)
    np.add.at(totals, rid_arr, logp)
    np.add.at(counts, rid_arr, 1)

    for ri in range(n_resp):
        if counts[ri] > 0 and total_pairs[ri] > 0:
            avg_logp = totals[ri] / counts[ri]
            coverage = counts[ri] / total_pairs[ri]
            fits[ri] = avg_logp + math.log(max(coverage, 1e-6))

    return fits


def train_router(experts, examples):
    R = len(experts)
    N = len(examples)
    global_vocab = set()
    for expert in experts:
        global_vocab.update(expert["vocab"])
    for ex in examples:
        global_vocab.update(ex["prompt"].lower().split())
    global_vocab = sorted(global_vocab)
    gidx = {w: i for i, w in enumerate(global_vocab)}
    V = len(global_vocab)

    print(f"router: {N} examples, {R} experts, {V} vocab")
    print("  precomputing expert fits...")
    all_responses = [ex["response"].lower().split() for ex in examples]
    fits = np.zeros((N, R), dtype=np.float32)
    for r, expert in enumerate(experts):
        fits[:, r] = expert_fits_batch(expert, all_responses)

    print("  building target distribution from route labels...")
    target_probs = np.zeros((N, R), dtype=np.float32)
    skipped = 0
    for i, ex in enumerate(examples):
        rids = ex["route_ids"]
        if not rids:
            skipped += 1
            continue
        route_fits = fits[i, rids]
        shifted = route_fits - route_fits.max()
        probs = np.exp(shifted / ROUTER_TEMP)
        probs /= probs.sum()
        for j, rid in enumerate(rids):
            target_probs[i, rid] = probs[j]
    if skipped:
        print(f"  warning: {skipped} examples had empty route_ids")

    print("  building prompt bag-of-words matrix...")
    X_router = np.zeros((N, V), dtype=np.float32)
    for i, ex in enumerate(examples):
        tokens = ex["prompt"].lower().split()
        ids = [gidx[t] for t in tokens if t in gidx]
        if ids:
            inv = 1.0 / len(ids)
            for j in ids:
                X_router[i, j] += inv

    print("  training router (full batch)...")
    W = np.zeros((R, V), dtype=np.float32)
    b = np.zeros(R, dtype=np.float32)

    for epoch in range(ROUTER_EPOCHS):
        logits = X_router @ W.T + b
        logits -= logits.max(axis=1, keepdims=True)
        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum(axis=1, keepdims=True)

        loss = -np.sum(target_probs * np.log(probs + 1e-12)) / N

        grad_logits = (probs - target_probs) / N
        dW = grad_logits.T @ X_router
        db = grad_logits.sum(axis=0)

        W -= ROUTER_LR * dW
        b -= ROUTER_LR * db

        if epoch % 20 == 0 or epoch == ROUTER_EPOCHS - 1:
            print(f"  router epoch {epoch:3d} loss {loss:.4f}")

    return W, b, global_vocab


def main(artifacts_dir):
    artifacts_dir = Path(artifacts_dir)
    experts_dir = artifacts_dir / "experts"
    experts_dir.mkdir(parents=True, exist_ok=True)

    root = Path(__file__).resolve().parents[2]
    dataset_dir = root / "dataset"

    print("Loading examples...")
    examples = load_examples(dataset_dir)
    print(f"  {len(examples)} examples with route labels")

    responses_by_domain = {}
    for ex in examples:
        if len(ex["route_ids"]) == 1:
            domain_id = ex["route_ids"][0]
            domain_name = DOMAINS[domain_id][0]
            responses_by_domain.setdefault(domain_name, []).append(ex["response"])

    print("Training experts...")
    experts = []
    for idx, (name, keywords) in enumerate(DOMAINS):
        extra = " ".join(responses_by_domain.get(name, []))
        combined = keywords + (" " + extra if extra else "")
        expert = train_expert(idx, name, combined, experts_dir)
        experts.append(expert)
        print(f"  expert {idx:2d} ({name}): vocab={len(expert['vocab'])}, "
              f"params={expert['params']}")

    print("Training router...")
    W_router, b_router, global_vocab = train_router(experts, examples)

    router_experts = [
        {"id": e["id"], "name": e["name"], "keywords": e["vocab"]}
        for e in experts
    ]
    final_experts = [
        {"id": e["id"], "name": e["name"], "vocab": e["vocab"],
         "d": e["d"], "E": e["E"].tolist(),
         "W": e["W"].tolist(), "b": e["b"].tolist()}
        for e in experts
    ]

    model = {
        "format": "tiny-moe-v2",
        "router": {
            "type": "linear_softmax",
            "temperature": 1.0,
            "experts": router_experts,
            "features": "prompt_bag_of_words",
            "vocab": global_vocab,
            "W": W_router.tolist(),
            "b": b_router.tolist(),
        },
        "experts": final_experts,
    }

    out = artifacts_dir / "moe_model.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(model, f, ensure_ascii=False)

    total_expert_params = sum(e["params"] for e in experts)
    router_params = len(experts) * len(global_vocab) + len(experts)
    print(f"\nSaved {out}")
    print(f"  experts: {len(experts)}, expert params: {total_expert_params}")
    print(f"  router: linear_softmax, params: {router_params}")
    print(f"  file size: {out.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifacts",
        default=str(Path(__file__).resolve().parents[2] / "artifacts"),
    )
    args = parser.parse_args()
    main(args.artifacts)
