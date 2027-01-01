from __future__ import annotations

import argparse

from python.moe.model import RutyMoEModel
from python.train.pipeline import (
    run_training,
    train_router_only,
    build_model_from_checkpoints,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ruty-MoE CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # === Обучение ===
    sub.add_parser(
        "train",
        help="Полный цикл: обучение экспертов -> сборка блоков -> роутер -> moe_model.npz",
    )

    sub.add_parser(
        "train-router",
        help="Обучить только роутер (если эксперты уже обучены)",
    )

    sub.add_parser(
        "build-model",
        help="Собрать moe_model.npz из уже готовых чекпоинтов экспертов",
    )

    # === Инференс ===
    run_p = sub.add_parser("run", help="Run inference from artifacts/moe_model.ruty")
    run_p.add_argument("--prompt", type=str, required=True)
    run_p.add_argument("--steps", type=int, default=32)
    run_p.add_argument("--top-k", type=int, default=2)
    run_p.add_argument("--top-tokens", type=int, default=10)
    run_p.add_argument("--temperature", type=float, default=1.0)
    run_p.add_argument("--router-temp", type=float, default=1.0)
    run_p.add_argument("--show-route", action="store_true")
    run_p.add_argument("--debug", action="store_true")
    run_p.add_argument("--sample", nargs="?", const=1, type=int, default=0)

    args = parser.parse_args()

    # === Обработка команд обучения ===
    if args.cmd == "train":
        run_training()
        return

    if args.cmd == "train-router":
        train_router_only()
        return

    if args.cmd == "build-model":
        build_model_from_checkpoints()
        return

    # === Инференс ===
    model = RutyMoEModel()
    try:
        n_samples = int(args.sample or 0)
        if n_samples > 0:
            for i in range(1, n_samples + 1):
                print(f"\n--- Sample {i} ---")
                text = model.generate(
                    prompt=args.prompt,
                    steps=args.steps,
                    top_k=args.top_k,
                    top_tokens=args.top_tokens,
                    temperature=args.temperature,
                    router_temp=args.router_temp,
                    sample=True,
                    show_route=args.show_route,
                    debug=args.debug,
                )
                print(f"[{i}] {text}")
        else:
            text = model.generate(
                prompt=args.prompt,
                steps=args.steps,
                top_k=args.top_k,
                top_tokens=args.top_tokens,
                temperature=args.temperature,
                router_temp=args.router_temp,
                sample=False,
                show_route=args.show_route,
                debug=args.debug,
            )
            print(text)
    finally:
        model.close()


if __name__ == "__main__":
    main()
