
import json
import math
import random
import re


class MoEModel:
    FALLBACK = (
        "Я пока знаю только несколько тем: код, математика, кулинария, космос, "
        "музыка, спорт, история и путешествия. Попробуйте, например, «космос»."
    )

    def __init__(self, model_path):
        with open(model_path, encoding="utf-8") as f:
            model = json.load(f)

        self.format = model["format"]

        router = model["router"]
        self.router_type = router["type"]
        self.temperature = router.get("temperature", 1.0)

        self.router_experts = router["experts"]
        self.router_W = router.get("W")
        self.router_b = router.get("b", [])

        self.expert_map = router.get("expert_map")

        stored_experts = model["experts"]

        # Поддерживаем словарь весов v3 и список экспертов v2.
        if isinstance(stored_experts, dict):
            self.weight_store = stored_experts
        elif isinstance(stored_experts, list):
            self.weight_store = {}

            for index, expert in enumerate(stored_experts):
                weight_key = f"expert_{expert.get('id', index):02d}"
                self.weight_store[weight_key] = expert
        else:
            raise ValueError("Invalid experts storage format")

        # Для старого формата создаём карту автоматически.
        if self.expert_map is None:
            self.expert_map = {}

            for index, expert in enumerate(self.router_experts):
                name = expert["name"]
                weight_key = expert.get(
                    "weight_key",
                    f"expert_{expert.get('id', index):02d}",
                )

                if weight_key not in self.weight_store:
                    # Дополнительная совместимость со списком экспертов.
                    for key, stored in self.weight_store.items():
                        if stored.get("name") == name:
                            weight_key = key
                            break

                self.expert_map[name] = weight_key

        # Проверяем карту и формируем список в порядке выходов роутера.
        self.experts = []
        global_vocab = set()

        for router_expert in self.router_experts:
            name = router_expert["name"]

            weight_key = router_expert.get(
                "weight_key",
                self.expert_map.get(name),
            )

            if weight_key is None:
                raise ValueError(
                    f"Expert '{name}' has no entry in expert_map"
                )

            if weight_key not in self.weight_store:
                raise ValueError(
                    f"Expert '{name}' points to missing weights "
                    f"'{weight_key}'"
                )

            expert = self.weight_store[weight_key]

            if expert.get("name") != name:
                raise ValueError(
                    f"Expert map mismatch: '{name}' points to "
                    f"weights belonging to '{expert.get('name')}'"
                )

            expert["stoi"] = {
                word: i
                for i, word in enumerate(expert["vocab"])
            }

            self.experts.append(expert)
            global_vocab.update(expert["vocab"])

        self.global_vocab = sorted(global_vocab)
        self.gidx = {
            word: i
            for i, word in enumerate(self.global_vocab)
        }

        self.router_vocab = router.get("vocab", self.global_vocab)
        self.router_gidx = {
            word: i
            for i, word in enumerate(self.router_vocab)
        }

        if self.router_W is not None:
            if len(self.router_W) != len(self.router_experts):
                raise ValueError(
                    "Router W dimensions do not match router experts"
                )

            if len(self.router_b) != len(self.router_experts):
                raise ValueError(
                    "Router b dimensions do not match router experts"
                )

    @staticmethod
    def normalize(text):
        return re.sub(r"[^\w\s]", "", text.lower())

    @staticmethod
    def _softmax(values):
        if not values:
            return []

        maximum = max(values)
        exponents = [
            math.exp(value - maximum)
            for value in values
        ]

        total = sum(exponents)

        if total == 0:
            return [1.0 / len(values)] * len(values)

        return [
            value / total
            for value in exponents
        ]

    def router_weights(self, prompt):
        if (
            self.router_type == "linear_softmax"
            and self.router_W is not None
        ):
            tokens = self.normalize(prompt).split()
            R = len(self.router_experts)

            if R == 0:
                return []

            if not tokens:
                return [1.0 / R] * R

            scale = 1.0 / len(tokens)
            counts = {}

            for token in tokens:
                if token in self.router_gidx:
                    counts[token] = counts.get(token, 0) + 1

            logits = []

            for r in range(R):
                logit = self.router_b[r]

                for word, count in counts.items():
                    word_id = self.router_gidx[word]

                    logit += (
                        self.router_W[r][word_id]
                        * count
                        * scale
                    )

                logits.append(logit * self.temperature)

            return self._softmax(logits)

        words = self.normalize(prompt).split()

        scores = [
            sum(
                1
                for word in words
                if word in expert["keywords"]
            )
            for expert in self.router_experts
        ]

        return self._softmax([
            score * self.temperature
            for score in scores
        ])

    def expert_probs(self, expert, word):
        word = self.normalize(word)

        if word not in expert["stoi"]:
            return None

        x = expert["E"][expert["stoi"][word]]
        d = expert["d"]

        logits = [
            sum(
                expert["W"][j][k] * x[k]
                for k in range(d)
            ) + expert["b"][j]
            for j in range(len(expert["vocab"]))
        ]

        return self._softmax(logits)

    def combine(self, prompt, current_word):
        alpha = self.router_weights(prompt)

        P = [0.0] * len(self.global_vocab)
        used = []

        # self.experts уже выстроен в порядке router.experts.
        # Каждый элемент найден через expert_map.
        for r, expert in enumerate(self.experts):
            probs = self.expert_probs(expert, current_word)

            if probs is None:
                continue

            used.append(expert["name"])

            for j, word in enumerate(expert["vocab"]):
                P[self.gidx[word]] += alpha[r] * probs[j]

        total = sum(P)

        if total == 0:
            return None, alpha, used

        return [
            probability / total
            for probability in P
        ], alpha, used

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
            probabilities, _, _ = self.combine(
                start,
                current,
            )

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
                index = max(
                    range(len(probabilities)),
                    key=lambda j: probabilities[j],
                )

            current = self.global_vocab[index]
            output.append(current)

        return " ".join(output)

