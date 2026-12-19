import argparse
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ARTIFACTS = ROOT / "artifacts"


def main():
    parser = argparse.ArgumentParser(description="Ruty-MoE: tiny Mixture of Experts")
    parser.add_argument("--artifacts", default=str(DEFAULT_ARTIFACTS))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("train", help="train 8 experts separately -> artifacts/")
    sub.add_parser("convert", help="convert map + experts into single moe_model.json")
    sub.add_parser("router", help="train learned router -> artifacts/moe_model.json")
    run_p = sub.add_parser("run", help="generation demo")
    run_p.add_argument("--prompt", help="single prompt to generate from")
    run_p.add_argument("--steps", type=int, default=8)
    run_p.add_argument("--sample", action="store_true")
    args = parser.parse_args()

    if args.command == "train":
        from python.train.train_experts import main as train_main
        train_main(args.artifacts)
    elif args.command == "convert":
        from python.train.convert_to_single import main as convert_main
        convert_main(args.artifacts)
    elif args.command == "router":
        from python.train.train_router import main as router_main
        router_main(args.artifacts)
    elif args.command == "run":
        from python.moe.model import MoEModel

        model = MoEModel(Path(args.artifacts) / "moe_model.json")
        rng = random.Random(3)
        if args.prompt:
            print(model.generate(args.prompt, steps=args.steps, sample=args.sample, rng=rng))
            return
        print(f"Loaded {model.format}: {len(model.experts)} experts, router={model.router_type}")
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


if __name__ == "__main__":
    main()
