"""
RunningMeanStd — Welford 온라인 알고리즘으로 배치 통계를 추적.
관측 정규화에 사용한다.
"""

from __future__ import annotations
import numpy as np


class RunningMeanStd:
    """배치 단위로 업데이트되는 running mean / variance."""

    def __init__(self, shape: tuple, epsilon: float = 1e-4):
        self.mean  = np.zeros(shape, dtype=np.float64)
        self.var   = np.ones(shape,  dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray):
        """x: [..., shape]  — 임의 배치 차원 앞에 shape이 trailing."""
        x = x.reshape(-1, *self.mean.shape)
        batch_mean  = x.mean(axis=0)
        batch_var   = x.var(axis=0)
        batch_count = x.shape[0]

        delta     = batch_mean - self.mean
        tot_count = self.count + batch_count

        self.mean   = self.mean + delta * batch_count / tot_count
        m_a = self.var   * self.count
        m_b = batch_var  * batch_count
        self.var    = (m_a + m_b + np.square(delta) * self.count * batch_count / tot_count) / tot_count
        self.count  = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / (np.sqrt(self.var) + 1e-8)).astype(np.float32)
