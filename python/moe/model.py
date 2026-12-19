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
        with open(model_path) as f:
            model = json.load(f)
        self.format = model["format"]
        router = model["router"]
        self.router_type = router["type"]
        self.temperature = router["temperature"]
        self.router_experts = router["experts"]
        self.experts = []
        global_vocab = set()
        for e in model["experts"]:
            e["stoi"] = {w: i for i, w in enumerate(e["vocab"])}
            self.experts.append(e)
            global_vocab.update(e["vocab"])
        self.global_vocab = sorted(global_vocab)
        self.gidx = {w: i for i, w in enumerate(self.global_vocab)}

    @staticmethod
    def normalize(text):
        return re.sub(r"[^\w\s]", "", text.lower())

    @staticmethod
    def _softmax(v):
        m = max(v)
        ex = [math.exp(x - m) for x in v]
        s = sum(ex)
        return [e / s for e in ex]

    def router_weights(self, prompt):
        words = self.normalize(prompt).split()
        scores = [sum(1 for w in words if w in e["keywords"])
                  for e in self.router_experts]
        return self._softmax([score * self.temperature for score in scores])

    def expert_probs(self, exp, word):
        word = self.normalize(word)
        if word not in exp["stoi"]:
            return None
        x = exp["E"][exp["stoi"][word]]
        d = exp["d"]
        logits = [
            sum(exp["W"][j][k] * x[k] for k in range(d)) + exp["b"][j]
            for j in range(len(exp["vocab"]))
        ]
        return self._softmax(logits)

    def combine(self, prompt, current_word):
        alpha = self.router_weights(prompt)
        P = [0.0] * len(self.global_vocab)
        used = []
        for r, exp in enumerate(self.experts):
            probs = self.expert_probs(exp, current_word)
            if probs is None:
                continue
            used.append(exp["name"])
            for j, w in enumerate(exp["vocab"]):
                P[self.gidx[w]] += alpha[r] * probs[j]
        s = sum(P)
        if s == 0:
            return None, alpha, used
        return [p / s for p in P], alpha, used

    def find_start(self, prompt):
        tokens = self.normalize(prompt).split()
        for token in reversed(tokens):
            if token in self.gidx:
                return token
            for cut in range(1, 4):
                if len(token) > cut and token[:-cut] in self.gidx:
                    return token[:-cut]
        return None

    def generate(self, start, steps=8, sample=False, rng=None):
        rng = rng or random.Random()
        current = self.find_start(start)
        if current is None:
            return self.FALLBACK
        out = [current]
        for _ in range(steps):
            P, _, _ = self.combine(start, current)
            if P is None:
                break
            if sample:
                r = rng.random()
                acc = 0.0
                idx = len(P) - 1
                for j, p in enumerate(P):
                    acc += p
                    if r <= acc:
                        idx = j
                        break
            else:
                idx = max(range(len(P)), key=lambda j: P[j])
            current = self.global_vocab[idx]
            out.append(current)
        return " ".join(out)
