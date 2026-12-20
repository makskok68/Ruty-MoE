
import json
import math
import random
import re

import numpy as np


class MoEModel:
    FALLBACK = (
        "Я пока знаю только несколько тем: код, математика, кулинария, космос, "
        "музыка, спорт, история и путешествия. Попробуйте, например, «космос»."
    )

    def __init__(self, model_path):
        with np.load(model_path, allow_pickle=False) as archive:
            if "metadata_json" not in archive:
                raise ValueError("NPZ archive has no metadata_json")

            metadata = json.loads(
                str(archive["metadata_json"].item())
            )

            self.format = metadata["format"]
            self.name = metadata.get("name", "Unknown model")
            self.version = metadata.get("version", 0)

            router = metadata["router"]

            self.router_type = router["type"]
            self.temperature = float(
                router.get("temperature", 1.0)
            )

            self.router_experts = router["experts"]
            self.expert_map = router["expert_map"]

            self.router_vocab = router["vocab"]
            self.router_gidx = {
                word: i
                for i, word in enumerate(self.router_vocab)
            }

            self.router_W = np.array(
                archive["router_W"],
                dtype=np.float32,
            )
            self.router_b = np.array(
                archive["router_b"],
                dtype=np.float32,
            )

            stored_experts = metadata["experts"]
            self.experts = []
            global_vocab = set()

            for router_expert in self.router_experts:
                name = router_expert["name"]

                # Разрешаем логическое имя через expert_map.
                weight_key = self.expert_map.get(name)

                if weight_key is None:
                    raise ValueError(
                        f"Expert '{name}' missing from expert_map"
                    )

                if weight_key not in stored_experts:
                    raise ValueError(
                        f"Missing expert metadata: '{weight_key}'"
                    )

                info = stored_experts[weight_key]

                if info["name"] != name:
                    raise ValueError(
                        f"Expert map mismatch: '{name}' points to "
                        f"'{info['name']}'"
                    )

                expert = {
                    "id": info["id"],
                    "name": name,
                    "vocab": info["vocab"],
                    "d": info["d"],
                    "E": np.array(
                        archive[f"{weight_key}_E"],
                        dtype=np.float32,
                    ),
                    "W": np.array(
                        archive[f"{weight_key}_W"],
                        dtype=np.float32,
                    ),
                    "b": np.array(
                        archive[f"{weight_key}_b"],
                        dtype=np.float32,
                    ),
                }

                expert["stoi"] = {
                    word: i
                    for i, word in enumerate(expert["vocab"])
                }

                if expert["E"].shape != (
                    len(expert["vocab"]), expert["d"]
                ):
                    raise ValueError(
                        f"Invalid E dimensions for expert '{name}'"
                    )

                if expert["W"].shape != (
                    len(expert["vocab"]), expert["d"]
                ):
                    raise ValueError(
                        f"Invalid W dimensions for expert '{name}'"
                    )

                if expert["b"].shape != (len(expert["vocab"]),):
                    raise ValueError(
                        f"Invalid b dimensions for expert '{name}'"
                    )

                self.experts.append(expert)
                global_vocab.update(expert["vocab"])

        self.global_vocab = sorted(global_vocab)
        self.gidx = {
            word: i
            for i, word in enumerate(self.global_vocab)
        }

        R = len(self.router_experts)
        V = len(self.router_vocab)

        if self.router_W.shape != (R, V):
            raise ValueError("Router W dimensions do not match metadata")

        if self.router_b.shape != (R,):
            raise ValueError("Router b dimensions do not match metadata")

    @staticmethod
    def normalize(text):
        return re.sub(r"[^\w\s]", "", text.lower())

    @staticmethod
    def _softmax(values):
        values = np.asarray(values, dtype=np.float64)

        if values.size == 0:
            return np.array([], dtype=np.float64)

        values = values - np.max(values)
        exponents = np.exp(values)
        total = exponents.sum()

        if total == 0:
            return np.full(
                len(values),
                1.0 / len(values),
                dtype=np.float64,
            )

        return exponents / total

    def router_weights(self, prompt):
        if self.router_type == "linear_softmax":
            tokens = self.normalize(prompt).split()
            R = len(self.router_experts)

            if R == 0:
                return []

            if not tokens:
                return np.full(R, 1.0 / R)

            ids = [
                self.router_gidx[token]
                for token in tokens
                if token in self.router_gidx
            ]

            if not ids:
                return np.full(R, 1.0 / R)

            counts = np.bincount(
                ids,
                minlength=len(self.router_vocab),
            ).astype(np.float32)

            counts /= len(tokens)

            logits = (
                self.router_W @ counts + self.router_b
            ) * self.temperature

            return self._softmax(logits)

        words = self.normalize(prompt).split()

        scores = [
            sum(
                1 for word in words
                if word in expert["keywords"]
            )
            for expert in self.router_experts
        ]

        return self._softmax(
            np.asarray(scores) * self.temperature
        )

    def expert_probs(self, expert, word):
        word = self.normalize(word)

        if word not in expert["stoi"]:
            return None

        x = expert["E"][expert["stoi"][word]]

        logits = expert["W"] @ x + expert["b"]

        return self._softmax(logits)

    def combine(self, prompt, current_word):
        alpha = self.router_weights(prompt)

        P = np.zeros(
            len(self.global_vocab),
            dtype=np.float64,
        )

        used = []

        for r, expert in enumerate(self.experts):
            probs = self.expert_probs(expert, current_word)

            if probs is None:
                continue

            used.append(expert["name"])

            indexes = [
                self.gidx[word]
                for word in expert["vocab"]
            ]

            P[indexes] += alpha[r] * probs

        total = P.sum()

        if total == 0:
            return None, alpha, used

        return P / total, alpha, used

    def find_start(self, prompt):
        tokens = self.normalize(prompt).split()

        for token in reversed(tokens):
            if token in self.gidx:
                return token

            for cut in range(1, 4):
                if len(token) > cut:
                    candidate = token[:-cut]

                    if candidate in self.gidx:
                        return candidate

        return None

    def generate(self, start, steps=8, sample=False, rng=None):
        rng = rng or random.Random()

        current = self.find_start(start)

        if current is None:
            return self.FALLBACK

        output = [current]

        for _ in range(steps):
            probabilities, _, _ = self.combine(start, current)

            if probabilities is None:
                break

            if sample:
                value = rng.random()
                accumulated = 0.0
                index = len(probabilities) - 1

                for j, probability in enumerate(probabilities):
                    accumulated += probability

                    if value <= accumulated:
                        index = j
                        break
            else:
                index = int(np.argmax(probabilities))

            current = self.global_vocab[index]
            output.append(current)

        return " ".join(output)

