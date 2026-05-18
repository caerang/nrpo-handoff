"""
M²GRPO — Multi-Agent Group-Relative Policy Optimization (MAGRPO).

Critic-free. G개 병렬 환경의 episodic return을 에이전트별로 z-score 정규화해
advantage를 만들고 PPO-clip으로 shared actor를 업데이트한다.

핵심 수식 (arXiv:2604.19404, 식 5–6):
  R^i_j  = Σ_t γ^t r^i_{j,t}            (episode return, [G, N])
  A^i_j  = (R^i_j - mean_i) / (std_i + ε) (MAGRPO advantage, axis=0 정규화)
  L_i(θ) = E_{j,t}[min(ρ A^i_j, clip(ρ, 1±ε_clip) A^i_j)]

그룹 정의: 에이전트 i의 G개 병렬 환경 trajectory (열 방향 비교).
→ 에이전트 간 비교는 NRPO에서 수행.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict

from src.algorithms.mappo import SharedActor


# ──────────────────────────────────────────────────────────────────────────────
# 함수형 유틸리티
# ──────────────────────────────────────────────────────────────────────────────

def compute_episode_returns(
    rewards: np.ndarray,  # [T, N]
    gamma: float,
) -> np.ndarray:          # [N]
    """에피소드 discounted return: R^i = Σ_t γ^t r^i_t."""
    T, N = rewards.shape
    R = np.zeros(N, dtype=np.float64)
    discount = 1.0
    for t in range(T):
        R += discount * rewards[t]
        discount *= gamma
    return R.astype(np.float32)


def compute_magrpo_advantages(
    returns: np.ndarray,  # [G, N]
    eps: float = 1e-8,
) -> np.ndarray:           # [G, N]
    """MAGRPO 어드밴티지: 에이전트별(열 방향) z-score 정규화.

    axis=0 (환경 축)으로 정규화 → 그룹 = "에이전트 i의 G개 환경".
    axis=1 (에이전트 축)로 정규화하면 NRPO가 됨 — 혼동 주의.
    """
    mean = returns.mean(axis=0, keepdims=True)  # [1, N]
    std  = returns.std(axis=0,  keepdims=True)  # [1, N]
    return ((returns - mean) / (std + eps)).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# M2GRPO 클래스
# ──────────────────────────────────────────────────────────────────────────────

class M2GRPO:
    """Critic-free M²GRPO: MAGRPO advantage + PPO-clip."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        n_agents: int,
        G: int = 10,
        gamma: float = 0.99,
        clip_eps: float = 0.2,
        lr: float = 1e-3,
        n_epochs: int = 4,
        max_grad_norm: float = 0.5,
        entropy_coeff: float = 0.0,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_agents = n_agents
        self.G = G
        self.gamma = gamma
        self.clip_eps = clip_eps
        self.n_epochs = n_epochs
        self.max_grad_norm = max_grad_norm
        self.entropy_coeff = entropy_coeff
        self.device = torch.device(device)

        self.actor = SharedActor(obs_dim, act_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

    # ──────────────────────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def get_actions(
        self, obs_dict: Dict[int, np.ndarray]
    ) -> tuple[Dict[int, np.ndarray], Dict[int, float]]:
        """stochastic 행동 샘플링."""
        actions, log_probs = {}, {}
        for i in range(self.n_agents):
            obs_t = torch.FloatTensor(obs_dict[i]).unsqueeze(0).to(self.device)
            a, lp = self.actor.sample(obs_t)
            actions[i] = a.squeeze(0).cpu().numpy()
            log_probs[i] = lp.item()
        return actions, log_probs

    @torch.no_grad()
    def get_deterministic_actions(
        self, obs_dict: Dict[int, np.ndarray]
    ) -> Dict[int, np.ndarray]:
        """시각화용 결정론적 행동."""
        actions = {}
        for i in range(self.n_agents):
            obs_t = torch.FloatTensor(obs_dict[i]).unsqueeze(0).to(self.device)
            dist = self.actor._dist(obs_t)
            actions[i] = dist.mean.clamp(-1.0, 1.0).squeeze(0).cpu().numpy()
        return actions

    # ──────────────────────────────────────────────────────────────────────────
    # PPO-clip update
    # ──────────────────────────────────────────────────────────────────────────

    def update(self, buffer: dict) -> dict:
        """
        buffer keys:
          obs        [G, T, N, obs_dim]
          actions    [G, T, N, act_dim]   raw (un-clamped)
          log_probs  [G, T, N]            old (behavior policy)
          advantages [G, N]               episode-level MAGRPO advantage
        """
        obs    = torch.FloatTensor(buffer["obs"]).to(self.device)         # [G, T, N, D]
        acts   = torch.FloatTensor(buffer["actions"]).to(self.device)     # [G, T, N, A]
        old_lp = torch.FloatTensor(buffer["log_probs"]).to(self.device)   # [G, T, N]
        adv_ep = torch.FloatTensor(buffer["advantages"]).to(self.device)  # [G, N]

        G, T, N, D = obs.shape

        # episode-level advantage [G, N] → [G, T, N] broadcast
        adv_step = adv_ep.unsqueeze(1).expand(G, T, N)  # [G, T, N]

        # actor 입력용으로 flatten: [G*T*N, D]
        obs_flat  = obs.reshape(G * T * N, D)
        acts_flat = acts.reshape(G * T * N, -1)
        old_lp_flat = old_lp.reshape(G * T * N)
        adv_flat    = adv_step.reshape(G * T * N)

        if not (torch.isfinite(obs_flat).all() and torch.isfinite(acts_flat).all()):
            return {"actor_loss": 0.0, "entropy": 0.0}

        actor_losses, entropies = [], []
        for _ in range(self.n_epochs):
            self.optimizer.zero_grad()

            new_lp, entropy = self.actor.evaluate(obs_flat, acts_flat)  # [G*T*N]

            if not torch.isfinite(new_lp).all():
                break

            log_ratio = (new_lp - old_lp_flat.detach()).clamp(-5.0, 5.0)
            ratio     = log_ratio.exp()
            clip_r    = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
            actor_loss = -torch.min(ratio * adv_flat, clip_r * adv_flat).mean()

            loss = actor_loss - self.entropy_coeff * entropy.mean()

            if not torch.isfinite(loss):
                break

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.max_grad_norm
            )
            if torch.isfinite(grad_norm):
                self.optimizer.step()

            actor_losses.append(actor_loss.item())
            entropies.append(entropy.mean().item())

        if not actor_losses:
            return {"actor_loss": 0.0, "entropy": 0.0}

        return {
            "actor_loss": float(np.mean(actor_losses)),
            "entropy":    float(np.mean(entropies)),
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Checkpoint
    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: str):
        torch.save({
            "actor":     self.actor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
