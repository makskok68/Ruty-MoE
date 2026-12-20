import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from python.core.schema import MODEL_FORMAT, MODEL_NAME, MODEL_VERSION, NeuronMap
from python.core.tokenizer import BOS_ID, UNK_ID, Tokenizer
from python.data.loader import load_examples
from python.moe.blocks import save_superblocks
from python.moe.router import train_router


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

D = 20
CONTEXT_LEN = 3
EPOCHS = 230
REPEATS = 2
LR = 0.5
BATCH_SIZE = 128

ROUTER_EPOCHS = 1000
ROUTER_LR = 0.03
ROUTER_L2 = 1e-4
ROUTER_SEED = 42


def train_single_expert(
    idx: int,
    name: str,
    token_ids: list[int],
    vocab_size: int,
    d: int = D,
    context_len: int = CONTEXT_LEN,
    epochs: int = EPOCHS,
    repeats: int = REPEATS,
    lr: float = LR,
    batch_size: int = BATCH_SIZE,
) -> dict:
    """Обучает эксперта с окном CONTEXT_LEN токенов на его локальном словаре."""
    if len(token_ids) < 2:
        raise ValueError(f"Expert {idx:02d} ({name}): too few tokens ({len(token_ids)})")

    t0 = time.perf_counter()

    padded_raw = [BOS_ID] * context_len + token_ids
    seen_ids = np.array(sorted(set(padded_raw)), dtype=np.int32)
    v_local = len(seen_ids)
    g2l = {int(gid): i for i, gid in enumerate(seen_ids)}

    local_seq = np.array([g2l[gid] for gid in padded_raw], dtype=np.int32)
    base_len = len(token_ids)

    ctx_rows = []
    nxt_rows = []
    for pos in range(context_len, context_len + base_len):
        ctx_rows.append(local_seq[pos - context_len:pos])
        nxt_rows.append(local_seq[pos])

    ctx_all = np.tile(np.array(ctx_rows, dtype=np.int32), (repeats, 1))
    nxt_all = np.tile(np.array(nxt_rows, dtype=np.int32), repeats)
    n_pairs = len(nxt_all)

    rng = np.random.default_rng(idx)
    E_local = rng.normal(0.0, 0.1, (v_local, d)).astype(np.float32)
    W_local = rng.normal(0.0, 0.1, (v_local, d)).astype(np.float32)
    b_local = np.zeros(v_local, dtype=np.float32)
    # Инициализируем веса окна так, чтобы последний токен изначально был важнее старых.
    init_p = np.linspace(0.3, 1.0, context_len, dtype=np.float32)[:, None]
    P_local = np.repeat(init_p, d, axis=1)

    avg_loss = 0.0
    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n_pairs)
        total_loss = 0.0

        for start in range(0, n_pairs, batch_size):
            batch = perm[start:start + batch_size]
            ctx_b = ctx_all[batch]       # (B, C)
            nxt_b = nxt_all[batch]       # (B,)
            B = len(batch)

            emb = E_local[ctx_b]         # (B, C, D)
            X = np.sum(emb * P_local[None, :, :], axis=1)  # (B, D)

            logits = X @ W_local.T + b_local
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            total_loss += -np.log(probs[np.arange(B), nxt_b] + 1e-12).sum()

            grads = probs
            grads[np.arange(B), nxt_b] -= 1.0
            grads /= B

            dX = grads @ W_local
            dW = grads.T @ X
            db = grads.sum(axis=0)
            dP = np.sum(dX[:, None, :] * emb, axis=0)
            dEmb = dX[:, None, :] * P_local[None, :, :]

            b_local -= lr * db
            W_local -= lr * dW
            P_local -= lr * dP
            for c in range(context_len):
                np.add.at(E_local, ctx_b[:, c], -lr * dEmb[:, c, :])

        avg_loss = total_loss / max(1, n_pairs)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            sys.stdout.write(
                f"\rExpert {idx:02d} ({name}): loss {avg_loss:.4f} | epoch {epoch:3d}   "
            )
            sys.stdout.flush()

    E = np.zeros((vocab_size, d), dtype=np.float32)
    W = np.zeros((vocab_size, d), dtype=np.float32)
    b = np.full(vocab_size, -1e4, dtype=np.float32)

    E[seen_ids] = E_local
    W[seen_ids] = W_local
    b[seen_ids] = b_local
    # Служебные токены <unk> и <bos> никогда не должны предсказываться.
    b[UNK_ID] = -1e4
    b[BOS_ID] = -1e4

    elapsed = time.perf_counter() - t0
    print(
        f"\nEnding... seen={len(set(token_ids))}/{vocab_size} | "
        f"ctx={context_len} | pairs={n_pairs} | time={elapsed:.2f}s"
    )

    return {
        "id": idx,
        "name": name,
        "E": E,
        "W": W,
        "b": b,
        "P": P_local,
        "d": d,
        "final_loss": float(avg_loss),
    }


def main(artifacts_dir: str | Path):
    total_start = time.perf_counter()
    artifacts_dir = Path(artifacts_dir)
    blocks_dir = artifacts_dir / "blocks"
    root = Path(__file__).resolve().parents[2]
    dataset_dir = root / "dataset"

    domain_names = [name for name, _ in DOMAINS]
    print("Loading examples...")
    examples = load_examples(dataset_dir, domain_names, verbose=True)
    if not examples:
        raise SystemExit("No training examples found.")

    # Только реальные тексты датасета (без склейки ключевых слов DOMAINS).
    texts_by_domain = {idx: [] for idx in range(len(DOMAINS))}
    for ex in examples:
        for rid in ex["route_ids"]:
            texts_by_domain[rid].append(ex["response"])

    corpus = [ex["prompt"] for ex in examples] + [
        text for texts in texts_by_domain.values() for text in texts
    ]
    tokenizer = Tokenizer.build(corpus, min_freq=1)
    V = len(tokenizer)
    print(f"\nShared tokenizer vocab: {V}")
    print(
        f"Hyperparams: D={D}, CONTEXT_LEN={CONTEXT_LEN}, EPOCHS={EPOCHS}, "
        f"REPEATS={REPEATS}, LR={LR}, BATCH_SIZE={BATCH_SIZE}"
    )

    neuron_map = NeuronMap()
    experts = []

    print("\nTraining experts...")
    for idx, (name, _) in enumerate(DOMAINS):
        joined = " ".join(texts_by_domain[idx])
        token_ids = tokenizer.encode(joined, add_eos=True)
        expert = train_single_expert(
            idx, name, token_ids, vocab_size=V, d=D, context_len=CONTEXT_LEN
        )
        experts.append(expert)
        entry = neuron_map.register(expert_id=idx, name=name, vocab_size=V, d=D)
        print(f"  -> mapped to {entry['block_name']}[slot={entry['slot']}]")

    print("\nPacking SuperBlocks...")
    block_paths = save_superblocks(
        blocks_dir, experts, neuron_map, vocab_size=V, d=D, context_len=CONTEXT_LEN
    )
    for bp in block_paths:
        print(f"  saved {bp} ({bp.stat().st_size / 1024:.1f} KB)")

    print("\nTraining router...")
    t_router = time.perf_counter()
    W_router, b_router = train_router(
        examples,
        tokenizer,
        neuron_map,
        epochs=ROUTER_EPOCHS,
        lr=ROUTER_LR,
        l2=ROUTER_L2,
        seed=ROUTER_SEED,
        verbose=True,
    )
    print(f"  router time: {time.perf_counter() - t_router:.2f}s")

    metadata = {
        "format": MODEL_FORMAT,
        "name": MODEL_NAME,
        "version": MODEL_VERSION,
        "context_len": CONTEXT_LEN,
        "tokenizer": tokenizer.to_dict(),
        "neuron_map": neuron_map.to_dict(),
        "router": {
            "type": "linear_softmax",
            "features": "shared_tokenizer_bow",
        },
    }

    out = artifacts_dir / "moe_model.npz"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
        router_W=W_router,
        router_b=b_router,
    )

    total_time = time.perf_counter() - total_start
    print(f"\nSaved {out} ({out.stat().st_size / 1024:.1f} KB)")
    print(f"  model: {MODEL_NAME} v{MODEL_VERSION}")
    print(f"  experts: {len(experts)}, blocks: {len(block_paths)}, router params: {W_router.size + b_router.size}")
    print(f"  total training time: {total_time:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifacts",
        default=str(Path(__file__).resolve().parents[2] / "artifacts"),
    )
    args = parser.parse_args()
    main(args.artifacts)

