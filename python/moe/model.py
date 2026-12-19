import json

import numpy as np


class MoEModel:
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
            e["E"] = np.array(e["E"], dtype=np.float64)
            e["W"] = np.array(e["W"], dtype=np.float64)
            e["b"] = np.array(e["b"], dtype=np.float64)
            e["stoi"] = {w: i for i, w in enumerate(e["vocab"])}
            self.experts.append(e)
            global_vocab.update(e["vocab"])
        self.global_vocab = sorted(global_vocab)
        self.gidx = {w: i for i, w in enumerate(self.global_vocab)}

    @staticmethod
    def _softmax(v):
        v = np.asarray(v, dtype=np.float64)
        ex = np.exp(v - v.max())
        return ex / ex.sum()

    def router_weights(self, prompt):
        words = prompt.lower().split()
        scores = [sum(1 for w in words if w in e["keywords"])
                  for e in self.router_experts]
        return self._softmax(np.array(scores, dtype=np.float64) * self.temperature)

    def expert_probs(self, exp, word):
        if word not in exp["stoi"]:
            return None
        x = exp["E"][exp["stoi"][word]]
        return self._softmax(exp["W"] @ x + exp["b"])

    def combine(self, prompt, current_word):
        alpha = self.router_weights(prompt)
        P = np.zeros(len(self.global_vocab))
        used = []
        for r, exp in enumerate(self.experts):
            probs = self.expert_probs(exp, current_word)
            if probs is None:
                continue
            used.append(exp["name"])
            for j, w in enumerate(exp["vocab"]):
                P[self.gidx[w]] += alpha[r] * probs[j]
        s = P.sum()
        if s == 0:
            return None, alpha, used
        return P / s, alpha, used

    def generate(self, start, steps=8, sample=False, rng=None):
        rng = rng or np.random.default_rng()
        current = start
        out = [start]
        for _ in range(steps):
            P, _, _ = self.combine(start, current)
            if P is None:
                break
            if sample:
                idx = int(rng.choice(len(P), p=P))
            else:
                idx = int(P.argmax())
            current = self.global_vocab[idx]
            out.append(current)
        return " ".join(out)
