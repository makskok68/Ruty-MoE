import argparse
import json
from pathlib import Path


def main(artifacts_dir):
    artifacts_dir = Path(artifacts_dir)
    with open(artifacts_dir / "map.json") as f:
        expert_map = json.load(f)["experts"]

    router_experts = []
    experts = []
    total_params = 0
    for entry in expert_map:
        with open(artifacts_dir / entry["file"]) as f:
            data = json.load(f)
        router_experts.append({"id": entry["id"], "name": entry["name"],
                               "keywords": entry["keywords"]})
        experts.append({"id": entry["id"], "name": entry["name"],
                        "vocab": data["vocab"], "d": data["d"],
                        "E": data["E"], "W": data["W"], "b": data["b"]})
        d = data["d"]
        V = len(data["vocab"])
        total_params += 2 * V * d + V

    model = {
        "format": "tiny-moe-v1",
        "router": {"type": "keyword_softmax", "temperature": 2.0,
                   "experts": router_experts},
        "experts": experts,
    }
    out = artifacts_dir / "moe_model.json"
    with open(out, "w") as f:
        json.dump(model, f, ensure_ascii=False)

    print(f"Converted -> {out}")
    print(f"  router: {model['router']['type']}, temperature={model['router']['temperature']}")
    print(f"  experts: {len(experts)}, total expert params: {total_params}")
    print(f"  file size: {out.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts",
                        default=str(Path(__file__).resolve().parents[2] / "artifacts"))
    args = parser.parse_args()
    main(args.artifacts)
