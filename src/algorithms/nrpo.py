"""
NRPO — Neighbor-Relative Policy Optimization.

Critic-free. 같은 환경·step에서 공간 이웃 에이전트들의 즉시 보상을 baseline으로
step-level advantage를 계산하고 PPO-clip으로 shared actor를 업데이트한다.

핵심 수식:
  A^i_{j,t} = (r^i_{j,t} - μ^N(i)_{j,t}) / (σ^N(i)_{j,t} + ε)

  μ^N(i)_{j,t} = mean(r^k_{j,t} for k ∈ N(i))   ← 이웃 즉시 보상 평균
  σ^N(i)_{j,t} = std (r^k_{j,t} for k ∈ N(i))   ← 이웃 즉시 보상 표준편차

Graph Laplacian 동치 (분자):
  r^i_{j,t} - μ^N(i)_{j,t} = (L_rw r_{j,t})_i   (docs/nrpo-laplacian-proof.md)

M²GRPO 대비 차이:
  - 비교 축: 에이전트 이웃 (axis=-1) vs M²GRPO의 병렬 환경 (axis=0)
  - 시간 해상도: step-level vs episode-level
  - Advantages shape: [G, T, N] (broadcast 불필요) vs M²GRPO의 [G, N] → expand
"""

from __future__ import annotations

import numpy as np
import torch
from typing import Dict

from src.algorithms.mappo import SharedActor


# ──────────────────────────────────────────────────────────────────────────────
# 이웃 그래프
# ──────────────────────────────────────────────────────────────────────────────

def make_neighbor_graph(
    n_agents: int,
    graph_type: str = "full",
) -> np.ndarray:
    """인접 행렬 [N, N] 생성. 대각선=0 (자기 자신은 이웃 아님).

    graph_type:
      'full' — 모든 에이전트가 서로 이웃 (N=3 첫 구현, ablation baseline)
      확장 예정: 'ring', 'role', 'knn' (Week 6 ablation)
    """
    if graph_type == "full":
        return (np.ones((n_agents, n_agents), dtype=np.float32)
                - np.eye(n_agents, dtype=np.float32))
    raise ValueError(f"Unknown graph_type: '{graph_type}'. Supported: 'full'")


# ──────────────────────────────────────────────────────────────────────────────
# NRPO 어드밴티지
# ──────────────────────────────────────────────────────────────────────────────

def compute_nrpo_advantages(
    rewards: np.ndarray,         # [G, T, N]  step-level (reward_scale 적용 후)
    neighbor_graph: np.ndarray,  # [N, N]     adjacency matrix
    eps: float = 1e-8,
    adv_clip: float = 10.0,      # z-score 계산 후 magnitude 클리핑 (0 = 비활성)
) -> np.ndarray:                  # [G, T, N]
    """NRPO step-level advantage: 이웃 에이전트 보상 대비 z-score.

    For each (j, t, i):
      nbr = {k : neighbor_graph[i, k] > 0}
      μ = mean(r^k_{j,t} for k in nbr)
      σ = std (r^k_{j,t} for k in nbr)
      A^i_{j,t} = clip((r^i_{j,t} - μ) / (σ + ε), -adv_clip, adv_clip)

    분자 (r^i - μ^N(i))는 정규화 Graph Laplacian L_rw의 i번째 원소와 동치.
    → docs/nrpo-laplacian-proof.md 참조.

    adv_clip 필요성: N=3 full graph에서 이웃 수=2이므로 std ≈ 0일 때
    z-score가 수백~수억으로 폭발한다 (특히 충돌 발생 시).
    PPO의 log_ratio.clamp(-5,5)만으로는 gradient 크기를 제어하기 어려워
    advantage 단계에서 직접 클리핑한다.
    """
    G, T, N = rewards.shape
    advantages = np.zeros_like(rewards)

    for i in range(N):
        nbr_idx = np.where(neighbor_graph[i] > 0)[0]   # [|N(i)|]
        nbr_r   = rewards[:, :, nbr_idx]                # [G, T, |N(i)|]
        mu      = nbr_r.mean(axis=-1)                   # [G, T]
        sigma   = nbr_r.std(axis=-1)                    # [G, T]
        advantages[:, :, i] = (rewards[:, :, i] - mu) / (sigma + eps)

    if adv_clip > 0:
        advantages = np.clip(advantages, -adv_clip, adv_clip)

    return advantages.astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# NRPO 클래스
# ──────────────────────────────────────────────────────────────────────────────

class NRPO:
    """Critic-free NRPO: step-level neighbor-relative advantage + PPO-clip."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        n_agents: int,
        neighbor_graph: np.ndarray,
        G: int = 10,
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
        self.neighbor_graph = neighbor_graph
        self.G = G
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
        actions, log_probs = {}, {}
        for i in range(self.n_agents):
            obs_t = torch.FloatTensor(obs_dict[i]).unsqueeze(0).to(self.device)
            a, lp = self.actor.sample(obs_t)
            actions[i]   = a.squeeze(0).cpu().numpy()
            log_probs[i] = lp.item()
        return actions, log_probs

    @torch.no_grad()
    def get_deterministic_actions(
        self, obs_dict: Dict[int, np.ndarray]
    ) -> Dict[int, np.ndarray]:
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
          obs         [G, T, N, obs_dim]
          actions     [G, T, N, act_dim]   raw (un-clamped)
          log_probs   [G, T, N]            old (behavior policy)
          advantages  [G, T, N]            step-level NRPO (broadcast 불필요)
        """
        obs    = torch.FloatTensor(buffer["obs"]).to(self.device)        # [G, T, N, D]
        acts   = torch.FloatTensor(buffer["actions"]).to(self.device)    # [G, T, N, A]
        old_lp = torch.FloatTensor(buffer["log_probs"]).to(self.device)  # [G, T, N]
        adv    = torch.FloatTensor(buffer["advantages"]).to(self.device) # [G, T, N]

        G, T, N, D = obs.shape

        # [G, T, N] → flatten → [G*T*N]
        obs_flat    = obs.reshape(G * T * N, D)
        acts_flat   = acts.reshape(G * T * N, -1)
        old_lp_flat = old_lp.reshape(G * T * N)
        adv_flat    = adv.reshape(G * T * N)   # 이미 step-level, broadcast 없음

        if not (torch.isfinite(obs_flat).all() and torch.isfinite(acts_flat).all()):
            return {"actor_loss": 0.0, "entropy": 0.0}

        actor_losses, entropies = [], []
        for _ in range(self.n_epochs):
            self.optimizer.zero_grad()

            new_lp, entropy = self.actor.evaluate(obs_flat, acts_flat)  # [G*T*N]

            if not torch.isfinite(new_lp).all():
                break

            log_ratio  = (new_lp - old_lp_flat.detach()).clamp(-5.0, 5.0)
            ratio      = log_ratio.exp()
            clip_r     = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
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
