import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ARTIFACTS = ROOT / "artifacts"


def _ensure_model(artifacts_dir: Path) -> Path:
    model_path = artifacts_dir / "moe_model.json"
    if not model_path.exists():
        raise SystemExit(
            f"{model_path} not found.\n"
            "Run `python3 main.py train` first.\n"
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
                out = model.generate(args.prompt, steps=args.steps,
                                     sample=True, rng=rng)
                print(f"[{i + 1}] {out}")
        else:
            out = model.generate(args.prompt, steps=args.steps, sample=False)
            print(out)
        return

    rng = random.Random(3)
    print(f"Loaded {model.format}: {len(model.experts)} experts, "
          f"router={model.router_type}")

    print("\nRouter weights for prompt 'калькулятор':")
    alpha = model.router_weights("калькулятор")
    for e, a in zip(model.router_experts, alpha):
        if a > 0.01:
            print(f"  {e['name']}: {a:.3f}")

    print("\nGeneration (greedy):")
    for start in ["напиши", "рецепт", "ракета"]:
        print(f"  '{model.generate(start, rng=rng)}'")

    print("\nGeneration from ambiguous 'калькулятор' (sampling x3):")
    for _ in range(3):
        print(f"  '{model.generate('калькулятор', sample=True, rng=rng)}'")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ruty-MoE: tiny Mixture of Experts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Typical order:\n"
            "  python main.py train      # joint training: 20 experts + router -> moe_model.json\n"
            "  python main.py run        # demo\n"
            "\n"
            "Examples:\n"
            "  python main.py run --prompt 'привет'\n"
            "  python main.py run --prompt 'привет' --sample        # one sample\n"
            "  python main.py run --prompt 'привет' --sample 3      # three samples\n"
            "  python main.py run --prompt 'привет' --sample 3 --steps 12\n"
        ),
    )
    parser.add_argument("--artifacts", default=str(DEFAULT_ARTIFACTS))
    sub = parser.add_subparsers(dest="command", required=True)
<<<<<<< HEAD
    sub.add_parser("train", help="train 8 experts separately -> artifacts/")
    sub.add_parser("convert", help="convert map + experts into single moe_model.json")
    sub.add_parser("router", help="train learned router -> artifacts/moe_model.json")
=======

    sub.add_parser("train", help="joint training: 20 experts + router -> moe_model.json")

>>>>>>> e70e4eb (Active work)
    run_p = sub.add_parser("run", help="generation demo")
    run_p.add_argument("--prompt", help="single prompt to generate from")
    run_p.add_argument("--steps", type=int, default=8)
    run_p.add_argument(
        "--sample",
        nargs="?",
        const=1,
        type=int,
        default=0,
        metavar="N",
        help="sample instead of greedy; optional N = how many times "
             "(--sample = 1, --sample 3 = 3)",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
<<<<<<< HEAD
        from python.train.train_experts import main as train_main
        train_main(args.artifacts)
    elif args.command == "convert":
        from python.train.convert_to_single import main as convert_main
        convert_main(args.artifacts)
    elif args.command == "router":
        from python.train.train_router import main as router_main
        router_main(args.artifacts)
=======
        cmd_train(args)
>>>>>>> e70e4eb (Active work)
    elif args.command == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()
