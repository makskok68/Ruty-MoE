import argparse
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_ARTIFACTS = ROOT / "artifacts"
MODEL_NAME = "Ruty T:MoE Nano Experimental:V2"
MODEL_VERSION = 2


def _ensure_model(artifacts_dir: Path) -> Path:
    model_path = artifacts_dir / "moe_model.npz"
    if not model_path.exists():
        raise SystemExit(
            f"{model_path} not found.\n"
            "Run `python main.py train` first.\n"
        )
    return model_path


def cmd_train(args):
    from python.train.pipeline import main as train_main
    train_main(args.artifacts)


def cmd_run(args):
    from python.moe.model import MoEModel

    model = MoEModel(_ensure_model(Path(args.artifacts)))

    if args.prompt is not None:
        if not args.prompt.strip():
            raise SystemExit("--prompt is empty.")

        if args.show_route and not args.debug:
            chosen = model.route(
                args.prompt,
                top_k=args.top_k,
                temperature=args.router_temp,
            )
            route_str = ", ".join(f"{name}:{w:.2f}" for name, w in chosen)
            print(f"[route] {route_str}")

        n = args.sample
        if n > 0:
            rng = random.Random(3)
            for i in range(n):
                if args.debug:
                    print(f"\n--- Sample {i + 1} ---")
                out = model.generate(
                    args.prompt,
                    steps=args.steps,
                    sample=True,
                    temperature=args.temperature,
                    router_temperature=args.router_temp,
                    top_k=args.top_k,
                    rng=rng,
                    debug=args.debug,
                )
                print(f"[{i + 1}] {out}")
        else:
            out = model.generate(
                args.prompt,
                steps=args.steps,
                sample=False,
                temperature=args.temperature,
                router_temperature=args.router_temp,
                top_k=args.top_k,
                debug=args.debug,
            )
            print(out)
        return

    rng = random.Random(3)
    print(f"Model: {model.name} v{model.version}")
    print(
        f"Format: {model.format} | vocab={len(model.tokenizer)} | "
        f"experts={len(model.neuron_map.entries)}"
    )

    print(f"\nRoute for 'калькулятор' (top_k={args.top_k}):")
    for name, w in model.route("калькулятор", top_k=args.top_k, temperature=args.router_temp):
        print(f"  {name}: {w:.3f}")

    print("\nGeneration (greedy):")
    for start in ["напиши", "рецепт", "ракета"]:
        out = model.generate(
            start,
            steps=args.steps,
            top_k=args.top_k,
            rng=rng,
            debug=args.debug,
        )
        print(f"  '{out}'")

    print("\nGeneration from 'калькулятор' (sampling x3):")
    for _ in range(3):
        out = model.generate(
            "калькулятор",
            steps=args.steps,
            sample=True,
            temperature=args.temperature,
            router_temperature=args.router_temp,
            top_k=args.top_k,
            rng=rng,
            debug=args.debug,
        )
        print(f"  '{out}'")


def build_parser():
    parser = argparse.ArgumentParser(description=f"{MODEL_NAME} v{MODEL_VERSION}")
    parser.add_argument("--artifacts", default=str(DEFAULT_ARTIFACTS))
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("train", help="train experts -> superblocks + router -> moe_model.npz")

    run_p = sub.add_parser("run", help="generation demo")
    run_p.add_argument("--prompt", help="single prompt to generate from")
    run_p.add_argument("--steps", type=int, default=12)
    run_p.add_argument("--top-k", type=int, default=2, dest="top_k")
    run_p.add_argument("--temperature", type=float, default=1.0)
    run_p.add_argument("--router-temp", type=float, default=1.0, dest="router_temp")
    run_p.add_argument("--show-route", action="store_true", dest="show_route")
    run_p.add_argument("--debug", action="store_true")
    run_p.add_argument(
        "--sample",
        nargs="?",
        const=1,
        type=int,
        default=0,
        metavar="N",
    )
    return parser


def main():
    args = build_parser().parse_args()
    if args.command == "train":
        cmd_train(args)
    elif args.command == "run":
        cmd_run(args)


if __name__ == "__main__":
    main()

