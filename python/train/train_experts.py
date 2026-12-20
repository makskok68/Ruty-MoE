
import argparse
import json
from pathlib import Path

try:
    import numpy as np
except ImportError as e:
    raise SystemExit(
        f"This training script requires numpy ({e}).\n"
        "Install: python -m pip install numpy"
    )


MODEL_NAME = "Ruty T:MoE Nano Experimental"
MODEL_VERSION = 1
MODEL_FORMAT = "tiny-moe-npz-v1"

DOMAINS = [
    ("python_code", "напиши код python функция сортировка калькулятор цикл список словарь модуль импорт класс объект"),
    ("mathematics", "интеграл формула калькулятор математика производная график уравнение логарифм прогрессия степень корень"),
    ("cooking", "рецепт суп печь ингредиент температура кухня вкусный солить варить жарить нарезать подавать"),
    ("space", "космос планета звезда ракета орбита астрономия комета гравитация телескоп галактика астероид"),
    ("music", "музыка нота аккорд песня ритм концерт мелодия гитара барабан гармония соло аккомпанемент"),
    ("sport", "футбол матч команда гол тренер стадион игрок турнир счет судья раунд финал"),
    ("history", "история война империя царь древний летопись битва эпоха союз договор наследник хроника"),
    ("travel", "путешествие дорога карта вокзал поезд город страна маршрут компас чемодан билет"),
    ("creative", "придумай слоган название идея творчество стих рассказ девиз тост опиши короткий"),
    ("data", "данные таблица csv jsonl корреляция выборка среднее медиана гистограмма ключ фильтр"),
    ("extraction", "извлеки найди выдели дата email сумма имя адрес телефон время номер"),
    ("factual", "столица сколько кто автор когда год факт планета река гора город"),
    ("general", "привет спасибо помочь объясни короткий список шаги можешь уточни"),
    ("other", "разное прочее другое тема запрос"),
    ("planning", "план составь расписание подготовка проект задачи бюджет сроки"),
    ("reasoning", "сравни почему вывод логика причина следствие важно выгоднее"),
    ("routing", "маршрут эксперт направь переведи посчитай сократи проверь"),
    ("summarization", "сократи кратко суть вывод обобщи выдели итог"),
    ("support", "помощь поддержка проблема не работает как нельзя восстановить"),
    ("translation", "переведи как по-английски english translate язык значение значит"),
]

ROUTE_ALIASES = {
    "math": "mathematics",
    "code": "python_code",
    "safety": "other",
}

D = 20

EPOCHS = 230
REPEATS = 2
LR = 0.5
BATCH_SIZE = 64

ROUTER_EPOCHS = 1000
ROUTER_LR = 0.03
ROUTER_L2 = 1e-4
ROUTER_SEED = 42


def map_route(name, expert_names):
    mapped = ROUTE_ALIASES.get(name, name)
    return mapped if mapped in expert_names else None


def extract_user_prompt(record):
    messages = record.get("messages")

    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "user":
                return message.get("content", "") or ""

    return record.get("prompt", "") or record.get("text", "") or ""


def extract_assistant_response(record):
    messages = record.get("messages")

    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") == "assistant":
                return message.get("content", "") or ""

    return record.get("response", "") or ""


def load_examples(dataset_dir):
    registry_path = dataset_dir / "registry.json"

    if not registry_path.exists():
        raise FileNotFoundError(
            f"Dataset registry not found: {registry_path}"
        )

    registry = json.loads(
        registry_path.read_text(encoding="utf-8")
    )

    name_to_id = {
        name: i for i, (name, _) in enumerate(DOMAINS)
    }

    expert_names = set(name_to_id)
    examples = []

    for entry in registry.get("datasets", []):
        path = dataset_dir / entry["path"]

        if not path.exists():
            print(f"[WARN] Missing dataset: {path}")
            continue

        with path.open(encoding="utf-8") as f:
            for line_number, line in enumerate(f, 1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as e:
                    print(
                        f"[WARN] {path.name}:{line_number}: {e}"
                    )
                    continue

                prompt = extract_user_prompt(record)
                response = extract_assistant_response(record)

                if not prompt.strip() or not response.strip():
                    continue

                raw_routes = record.get("route") or []

                if isinstance(raw_routes, str):
                    raw_routes = [raw_routes]

                route_ids = []

                for route in raw_routes:
                    mapped = map_route(route, expert_names)

                    if mapped is not None:
                        route_id = name_to_id[mapped]

                        if route_id not in route_ids:
                            route_ids.append(route_id)

                if route_ids:
                    examples.append({
                        "prompt": prompt.strip(),
                        "response": response.strip(),
                        "route_ids": route_ids,
                    })

    return examples


def save_npz(path, metadata, **arrays):
    payload = {
        "metadata_json": np.asarray(
            json.dumps(metadata, ensure_ascii=False)
        )
    }

    for key, value in arrays.items():
        payload[key] = np.asarray(value, dtype=np.float32)

    np.savez_compressed(path, **payload)


def train_expert(idx, name, text, experts_dir):
    vocab = sorted(set(text.split()))
    V = len(vocab)

    if V < 2:
        raise ValueError(
            f"expert {name}: vocab too small ({V})"
        )

    stoi = {word: i for i, word in enumerate(vocab)}

    ids = np.array(
        [stoi[word] for word in text.split()] * REPEATS,
        dtype=np.int32,
    )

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
            probs = exp_l / exp_l.sum(
                axis=1, keepdims=True
            )

            target_p = probs[np.arange(B), nxt_b]
            total_loss += -np.log(
                target_p + 1e-12
            ).sum()

            grads = probs.copy()
            grads[np.arange(B), nxt_b] -= 1.0
            grads /= B

            dX = grads @ W
            dW = grads.T @ X
            db = grads.sum(axis=0)

            b -= LR * db
            W -= LR * dW

            np.add.at(E, cur_b, -LR * dX)

        if epoch % 10 == 0 or epoch == EPOCHS - 1:
            avg = total_loss / max(1, n_pairs)

            print(
                f"  expert {idx:2d} ({name}) "
                f"epoch {epoch:3d} loss {avg:.4f}"
            )

    prefix = f"expert_{idx:02d}"

    save_npz(
        experts_dir / f"{prefix}.npz",
        {
            "name": name,
            "id": idx,
            "d": D,
            "vocab": vocab,
            "format": "ruty-expert-npz-v1",
        },
        E=E,
        W=W,
        b=b,
    )

    return {
        "id": idx,
        "name": name,
        "vocab": vocab,
        "stoi": stoi,
        "E": E,
        "W": W,
        "b": b,
        "d": D,
        "params": 2 * V * D + V,
    }


def train_router(experts, examples):
    R = len(experts)
    N = len(examples)

    global_vocab = sorted({
        token
        for example in examples
        for token in example["prompt"].lower().split()
    })

    gidx = {
        word: i for i, word in enumerate(global_vocab)
    }

    V = len(global_vocab)

    print(
        f"router: {N} examples, {R} experts, {V} vocab"
    )
    print("  building prompt features...")

    X = np.zeros((N, V), dtype=np.float32)

    for i, example in enumerate(examples):
        tokens = example["prompt"].lower().split()

        for token in tokens:
            token_id = gidx.get(token)

            if token_id is not None:
                X[i, token_id] += 1.0

        total = X[i].sum()

        if total > 0:
            X[i] /= total

    Y = np.zeros((N, R), dtype=np.float32)

    for i, example in enumerate(examples):
        route_ids = sorted(set(
            rid
            for rid in example["route_ids"]
            if 0 <= rid < R
        ))

        if route_ids:
            weight = 1.0 / len(route_ids)

            for rid in route_ids:
                Y[i, rid] = weight

    valid = Y.sum(axis=1) > 0

    X = X[valid]
    Y = Y[valid]

    if len(X) == 0:
        raise ValueError(
            "Router has no valid training labels"
        )

    N = len(X)

    frequencies = Y.sum(axis=0)

    active = frequencies > 0

    class_weights = np.zeros(
        R, dtype=np.float32
    )

    class_weights[active] = (
        N / (active.sum() * frequencies[active])
    )

    sample_weights = (
        Y * class_weights
    ).sum(axis=1)

    sample_weights /= max(
        sample_weights.mean(), 1e-8
    )

    print("  active experts:", int(active.sum()))
    print("  training router...")

    rng = np.random.default_rng(ROUTER_SEED)

    W = rng.normal(
        0.0, 0.001, (R, V)
    ).astype(np.float32)

    b = np.zeros(R, dtype=np.float32)

    mW = np.zeros_like(W)
    vW = np.zeros_like(W)

    mb = np.zeros_like(b)
    vb = np.zeros_like(b)

    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    for epoch in range(1, ROUTER_EPOCHS + 1):
        logits = X @ W.T + b
        logits -= logits.max(axis=1, keepdims=True)

        exp_l = np.exp(logits)
        probs = exp_l / exp_l.sum(
            axis=1, keepdims=True
        )

        loss_per_example = -np.sum(
            Y * np.log(probs + 1e-12),
            axis=1
        )

        loss = np.sum(
            loss_per_example * sample_weights
        ) / N

        grad_logits = (
            (probs - Y) * sample_weights[:, None]
        ) / N

        dW = grad_logits.T @ X + ROUTER_L2 * W
        db = grad_logits.sum(axis=0)

        grad_norm = np.sqrt(
            np.sum(dW * dW) + np.sum(db * db)
        )

        if grad_norm > 5.0:
            scale = 5.0 / grad_norm
            dW *= scale
            db *= scale

        mW = beta1 * mW + (1 - beta1) * dW
        vW = beta2 * vW + (1 - beta2) * (dW * dW)

        mb = beta1 * mb + (1 - beta1) * db
        vb = beta2 * vb + (1 - beta2) * (db * db)

        correction1 = 1 - beta1 ** epoch
        correction2 = 1 - beta2 ** epoch

        mW_hat = mW / correction1
        vW_hat = vW / correction2

        mb_hat = mb / correction1
        vb_hat = vb / correction2

        W -= ROUTER_LR * mW_hat / (
            np.sqrt(vW_hat) + eps
        )

        b -= ROUTER_LR * mb_hat / (
            np.sqrt(vb_hat) + eps
        )

        if epoch == 1 or epoch % 100 == 0:
            predictions = probs.argmax(axis=1)
            targets = Y.argmax(axis=1)

            accuracy = np.mean(
                predictions == targets
            )

            print(
                f"  router epoch {epoch:4d} "
                f"loss {loss:.4f} "
                f"accuracy {accuracy:.3f}"
            )

    return W, b, global_vocab


def main(artifacts_dir):
    artifacts_dir = Path(artifacts_dir)

    experts_dir = artifacts_dir / "experts"
    experts_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    root = Path(__file__).resolve().parents[2]
    dataset_dir = root / "dataset"

    print("Loading examples...")

    examples = load_examples(dataset_dir)

    print(
        f"  {len(examples)} examples with route labels"
    )

    if not examples:
        raise SystemExit(
            "No training examples with route labels found."
        )

    responses_by_domain = {}

    for example in examples:
        if len(example["route_ids"]) == 1:
            domain_id = example["route_ids"][0]
            domain_name = DOMAINS[domain_id][0]

            responses_by_domain.setdefault(
                domain_name, []
            ).append(example["response"])

    print("Training experts...")

    experts = []

    for idx, (name, keywords) in enumerate(DOMAINS):
        extra = " ".join(
            responses_by_domain.get(name, [])
        )

        combined = keywords + (
            " " + extra if extra else ""
        )

        expert = train_expert(
            idx,
            name,
            combined,
            experts_dir,
        )

        experts.append(expert)

        print(
            f"  expert {idx:2d} ({name}): "
            f"vocab={len(expert['vocab'])}, "
            f"params={expert['params']}"
        )

    print("Training router...")

    W_router, b_router, global_vocab = train_router(
        experts,
        examples,
    )

    expert_map = {}
    router_experts = []
    expert_metadata = {}

    arrays = {
        "router_W": W_router,
        "router_b": b_router,
    }

    for expert in experts:
        prefix = f"expert_{expert['id']:02d}"
        name = expert["name"]

        expert_map[name] = prefix

        router_experts.append({
            "id": expert["id"],
            "name": name,
            "weight_key": prefix,
            "keywords": expert["vocab"],
        })

        expert_metadata[prefix] = {
            "id": expert["id"],
            "name": name,
            "vocab": expert["vocab"],
            "d": expert["d"],
        }

        arrays[f"{prefix}_E"] = expert["E"]
        arrays[f"{prefix}_W"] = expert["W"]
        arrays[f"{prefix}_b"] = expert["b"]

    metadata = {
        "format": MODEL_FORMAT,
        "name": MODEL_NAME,
        "version": MODEL_VERSION,
        "router": {
            "type": "linear_softmax",
            "temperature": 1.0,
            "experts": router_experts,
            "expert_map": expert_map,
            "features": "prompt_bag_of_words",
            "vocab": global_vocab,
        },
        "experts": expert_metadata,
    }

    out = artifacts_dir / "moe_model.npz"

    save_npz(
        out,
        metadata,
        **arrays,
    )

    total_expert_params = sum(
        expert["params"] for expert in experts
    )

    router_params = (
        W_router.size + b_router.size
    )

    print(f"\nSaved {out}")
    print(
        f"  model: {MODEL_NAME} v{MODEL_VERSION}"
    )
    print(
        f"  experts: {len(experts)}, "
        f"expert params: {total_expert_params}"
    )
    print(
        f"  router: linear_softmax, "
        f"params: {router_params}"
    )
    print(
        f"  total params: "
        f"{total_expert_params + router_params}"
    )
    print(
        f"  file size: {out.stat().st_size} bytes"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--artifacts",
        default=str(
            Path(__file__).resolve().parents[2]
            / "artifacts"
        ),
    )

    args = parser.parse_args()
    main(args.artifacts)

