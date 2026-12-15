"""Aggregate predictions incrementally across replica blocks (population variance)."""

import math
import torch


class ScoreAccumulator:
    def __init__(self, mode, temperature=0.1, beta=0.1):
        if mode not in {"mean", "max", "logsumexp", "uncertainty"} or temperature <= 0 or beta < 0:
            raise ValueError("Invalid aggregation settings")
        self.mode, self.temperature, self.beta = mode, temperature, beta
        self.count = 0

    def add(self, scores):
        scores = scores.float()
        n = scores.shape[1]
        if self.mode == "max":
            block = scores.amax(1)
            self.value = block if not self.count else torch.maximum(self.value, block)
        elif self.mode == "logsumexp":
            block = torch.logsumexp(scores / self.temperature, 1)
            self.value = block if not self.count else torch.logaddexp(self.value, block)
        else:
            block = scores.mean(1)
            if self.mode == "uncertainty":
                m2 = (scores - block[:, None]).square().sum(1)
            if not self.count:
                self.value = block
                if self.mode == "uncertainty":
                    self.m2 = m2
            else:
                delta = block - self.value
                if self.mode == "uncertainty":
                    self.m2 += m2 + delta.square() * (self.count * n / (self.count + n))
                self.value = self.value + delta * (n / (self.count + n))
        self.count += n

    def result(self):
        if self.mode == "logsumexp":
            return self.temperature * (self.value - math.log(self.count))
        if self.mode == "uncertainty":
            return self.value - self.beta * (self.m2 / self.count).sqrt()
        return self.value
