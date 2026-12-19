# main (idea)
Sorry, not yet. But they're on their way.

**Ruty-MoE** — tiny Mixture of Experts: 8 experts × ~500 params, each trained
separately, router + combiner share one expert map, and everything converts
into a single `moe_model.json`.

> Модель, которая обучится даже на картошке. Ну или на вашем компьютере —
> это уже как посмотреть: он считает, что у вас слабенький ноутбук. ✌️

## Quick start

Requires only Python 3; numpy is not needed.

```bash
python3 main.py train     # train 8 experts separately -> artifacts/
python3 main.py convert   # -> artifacts/moe_model.json (router + weights in one file)
python3 main.py router    # train learned router -> artifacts/moe_model.json
python3 main.py run       # generation demo
python3 main.py run --prompt "калькулятор" --sample
```

## Structure

- `main.py` — interface (train / convert / router / run)
- `python/train/` — `train_experts.py`, `convert_to_single.py`, `train_router.py`
- `python/moe/` — `model.py`: router, combiner, generation (pure Python)
- `artifacts/` — generated: `map.json`, `experts/`, `moe_model.json` (not committed)

## Dataset

`dataset/` contains eight JSONL files, one per expert. Each line has the form
`{"text": "..."}`. `dataset/registry.json` maps every file to its expert and
per-file settings (`weight`, `shuffle`, `repeat`, `max_tokens`). Registry paths
are relative to `dataset/` and may include nested directories.

## Conversation fallback

Input is lowercased and punctuation is stripped. If no known word is found,
`run --prompt ...` returns a short fallback instead of echoing the prompt.
Multi-word prompts use the last known word as the generation start.
