
import argparse
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ARTIFACTS = ROOT / "artifacts"

MODEL_NAME = "Ruty T:MoE Nano Experimental"
MODEL_VERSION = 1


def _ensure_model(artifacts_dir: Path) -> Path:
    model_path = artifacts_dir / "moe_model.npz"

    if not model_path.exists():
        raise SystemExit(
            f"{model_path} not found.\n"
            "Run `python main.py train` first.\n"
        )

    return model_path


def cmd_train(args):
    from python.train.train_experts import main as train_main

    train_main(args.artifacts)


def cmd_run(args):
    from python.moe.model import MoEModel

    model = MoEModel(_ensure_model(Path(args.artifacts)))

    if args.prompt is not None:
        if not args.prompt.strip():
            raise SystemExit("--prompt is empty.")

        n = args.sample

        if n > 0:
            rng = random.Random(3)

            for i in range(n):
                out = model.generate(
                    args.prompt,
                    steps=args.steps,
                    sample=True,
                    rng=rng,
                )
                print(f"[{i + 1}] {out}")
        else:
            out = model.generate(
                args.prompt,
                steps=args.steps,
                sample=False,
            )
            print(out)

        return

    rng = random.Random(3)

    print(f"Model: {model.name} v{model.version}")
    print(
        f"Loaded {model.format}: {len(model.experts)} experts, "
        f"router={model.router_type}"
    )

    print("\nRouter weights for prompt 'калькулятор':")

    alpha = model.router_weights("калькулятор")

    for expert, weight in zip(model.router_experts, alpha):
        if weight > 0.01:
            print(f"  {expert['name']}: {weight:.3f}")

    print("\nGeneration (greedy):")

    for start in ["напиши", "рецепт", "ракета"]:
        print(f"  '{model.generate(start, rng=rng)}'")

    print("\nGeneration from ambiguous 'калькулятор' (sampling x3):")

    for _ in range(3):
        print(
            f"  '{model.generate('калькулятор', sample=True, rng=rng)}'"
        )


def build_parser():
    parser = argparse.ArgumentParser(
        description=f"{MODEL_NAME} v{MODEL_VERSION}",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Typical order:\n"
            "  python main.py train      # train experts + router -> NPZ\n"
            "  python main.py run        # demo\n"
            "\n"
            "Examples:\n"
            "  python main.py run --prompt 'привет'\n"
            "  python main.py run --prompt 'привет' --sample\n"
            "  python main.py run --prompt 'привет' --sample 3\n"
            "  python main.py run --prompt 'привет' --sample 3 --steps 12\n"
        ),
    )

    parser.add_argument(
        "--artifacts",
        default=str(DEFAULT_ARTIFACTS),
    )

    sub = parser.add_subparsers(
        dest="command",
        required=True,
    )

    sub.add_parser(
        "train",
        help="train 20 experts + router -> moe_model.npz",
    )

    run_p = sub.add_parser(
        "run",
        help="generation demo",
    )

    run_p.add_argument(
        "--prompt",
        help="single prompt to generate from",
    )

    run_p.add_argument(
        "--steps",
        type=int,
        default=8,
    )

    run_p.add_argument(
        "--sample",
        nargs="?",
        const=1,
        type=int,
        default=0,
        metavar="N",
        help="sample instead of greedy; optional N = how many times",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        cmd_train(args)
    elif args.command == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()

