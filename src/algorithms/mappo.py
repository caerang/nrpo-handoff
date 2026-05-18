"""
MAPPO — Multi-Agent PPO with centralized critic.

Actor  : shared MLP, per-agent 관측 → continuous Gaussian action
Critic : centralized MLP, 전체 에이전트 관측 concat → scalar value

어드밴티지: 에이전트별 per-agent reward + 공유 centralized baseline으로 GAE 계산.
  delta^i_t = r^i_t + γ * V(s_{t+1}) - V(s_t)
  A^i_t     = GAE(delta^i)

docs/m2grpo-formation-baseline-tasks.md T2.1 기준:
  hidden=64, 2-layer, GAE λ=0.95, γ=0.99, clip ε=0.2, lr=1e-3, K=10
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
from typing import Dict, Tuple


class SharedActor(nn.Module):
    """모든 에이전트가 파라미터를 공유하는 MLP 정책."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.mean_head = nn.Linear(hidden, act_dim)
        # 상태 독립적 log_std (학습 가능)
        # -0.5로 초기화(σ≈0.61): 0.0(σ=1.0) 대비 탐색 노이즈를 줄여
        # goal 방향 신호(obs[4:6])와 advantage 간 상관관계를 더 명확하게 학습
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5))

        # 직교 초기화 (표준 PPO best practice)
        # 은닉층: sqrt(2) gain (Tanh 활성화에 최적)
        # 출력층: 0.01 gain → near-zero 초기 행동
        # Kaiming 기본값(0.14)은 일부 seed에서 큰 초기 행동 → formation 파괴 → critic 발산
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.mean_head.weight, gain=0.01)
        nn.init.zeros_(self.mean_head.bias)

    def _dist(self, obs: torch.Tensor) -> Normal:
        feat = self.net(obs)
        mean = self.mean_head(feat)
        std = self.log_std.clamp(-3.0, 0.5).exp().expand_as(mean)
        return Normal(mean, std, validate_args=False)

    def sample(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Fix 4: raw action에 대한 log_prob 계산 후 반환 (clamp 전).
        # clamp는 env.step()이 처리하므로 여기서는 하지 않는다.
        # 이전 버그: action = dist.sample().clamp(-1, 1); log_prob = dist.log_prob(clamped)
        # → boundary action에서 importance ratio 편향 발생 (density at ±1 ≠ tail probability)
        dist = self._dist(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob

    def evaluate(
        self, obs: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dist = self._dist(obs)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy


class CentralizedCritic(nn.Module):
    """전체 에이전트 관측을 concat해 단일 value를 출력하는 centralized critic."""

    def __init__(self, global_obs_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(global_obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        # 직교 초기화: 은닉층 sqrt(2), 출력층 1.0
        linear_layers = [l for l in self.net if isinstance(l, nn.Linear)]
        for layer in linear_layers[:-1]:
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(linear_layers[-1].weight, gain=1.0)
        nn.init.zeros_(linear_layers[-1].bias)

    def forward(self, global_obs: torch.Tensor) -> torch.Tensor:
        return self.net(global_obs).squeeze(-1)  # [B]


class MAPPO:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        n_agents: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        lr: float = 1e-3,
        n_epochs: int = 10,
        n_critic_epochs: int = 10,
        value_coeff: float = 0.5,
        entropy_coeff: float = 0.01,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
    ):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_agents = n_agents
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.n_epochs = n_epochs
        # Fix 5: 크리틱은 비정상 타깃(변화하는 정책·obs_rms)을 추적해야 하므로
        # 엑터보다 더 많은 epoch이 필요. 엑터·크리틱을 분리해 각각 최적 lr/epoch 부여.
        self.n_critic_epochs = n_critic_epochs
        self.value_coeff = value_coeff
        self.entropy_coeff = entropy_coeff
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        self.actor = SharedActor(obs_dim, act_dim).to(self.device)
        self.critic = CentralizedCritic(obs_dim * n_agents).to(self.device)

        # Fix 5: 분리된 옵티마이저.
        # 크리틱 lr = 엑터 lr × 3: 크리틱이 비정상 타깃을 더 빠르게 추적할 수 있도록.
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=lr * 3)

    # ──────────────────────────────────────────────────────────────────────────
    # Inference
    # ──────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def get_actions(
        self, obs_dict: Dict[int, np.ndarray]
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, float], float]:
        """stochastic 행동 샘플링 + centralized value 계산."""
        actions, log_probs, obs_list = {}, {}, []

        for i in range(self.n_agents):
            obs_t = torch.FloatTensor(obs_dict[i]).unsqueeze(0).to(self.device)
            a, lp = self.actor.sample(obs_t)
            actions[i] = a.squeeze(0).cpu().numpy()
            log_probs[i] = lp.item()
            obs_list.append(obs_dict[i])

        global_obs = torch.FloatTensor(np.concatenate(obs_list)).unsqueeze(0).to(self.device)
        value = self.critic(global_obs).item()

        return actions, log_probs, value

    @torch.no_grad()
    def get_deterministic_actions(
        self, obs_dict: Dict[int, np.ndarray]
    ) -> Dict[int, np.ndarray]:
        """시각화용 결정론적 행동 (mean 사용, env 전달 전 clamp)."""
        actions = {}
        for i in range(self.n_agents):
            obs_t = torch.FloatTensor(obs_dict[i]).unsqueeze(0).to(self.device)
            dist = self.actor._dist(obs_t)
            actions[i] = dist.mean.clamp(-1.0, 1.0).squeeze(0).cpu().numpy()
        return actions

    # ──────────────────────────────────────────────────────────────────────────
    # GAE
    # ──────────────────────────────────────────────────────────────────────────

    def compute_gae(
        self,
        rewards: np.ndarray,   # [T, N]  에이전트별 step 보상
        values: np.ndarray,    # [T]     centralized value
        next_value: float,     # bootstrap value (terminal obs)
        dones: np.ndarray,     # [T]     episode 종료 여부
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        각 에이전트의 per-agent reward + shared value baseline으로 GAE 계산.
        delta^i_t = r^i_t + γ * V(s_{t+1}) - V(s_t)

        returns: advantages [T, N], returns [T, N]
        """
        T = rewards.shape[0]
        advantages = np.zeros((T, self.n_agents), dtype=np.float32)
        gae = np.zeros(self.n_agents, dtype=np.float32)

        for t in reversed(range(T)):
            next_v = values[t + 1] if t + 1 < T else next_value
            # VFormationEnv는 true terminal 없이 max_steps truncation만 있음.
            # done=True일 때 next_v=0으로 설정하면 bootstrap 값을 버리는 편향 발생.
            delta = rewards[t] + self.gamma * next_v - values[t]  # [N]
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae

        returns = advantages + values[:, None]  # [T, N]
        return advantages, returns

    # ──────────────────────────────────────────────────────────────────────────
    # PPO update
    # ──────────────────────────────────────────────────────────────────────────

    def update(self, buffer: dict) -> dict:
        """
        buffer keys:
          obs        [T, N, obs_dim]
          actions    [T, N, act_dim]   raw (un-clamped) actions from sample()
          log_probs  [T, N]            (old, behavior policy, also raw)
          advantages [T, N]
          returns    [T, N]
        """
        obs  = torch.FloatTensor(buffer["obs"]).to(self.device)          # [T, N, D]
        acts = torch.FloatTensor(buffer["actions"]).to(self.device)      # [T, N, A]
        old_lp = torch.FloatTensor(buffer["log_probs"]).to(self.device)  # [T, N]
        adv  = torch.FloatTensor(buffer["advantages"]).to(self.device)   # [T, N]
        ret  = torch.FloatTensor(buffer["returns"]).to(self.device)      # [T, N]

        T, N, D = obs.shape
        global_obs = obs.reshape(T, N * D)      # [T, N*D]  — critic 입력
        obs_flat   = obs.reshape(T * N, D)      # [T*N, D]  — actor 입력
        acts_flat  = acts.reshape(T * N, -1)    # [T*N, A]  — raw actions
        old_lp_flat = old_lp.reshape(T * N)     # [T*N]

        # 입력 NaN 체크 — 관측이 이미 오염된 경우 업데이트 스킵
        if not (torch.isfinite(obs_flat).all() and torch.isfinite(acts_flat).all()):
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}

        # Per-agent advantage 정규화: leader(reward≈0)와 follower(reward≈-2/step)를
        # joint 정규화하면 leader advantage가 +1.4로 과대평가 → "go fast" 편향 발생.
        # 각 에이전트별로 독립 정규화해 균형 잡힌 학습 신호 제공.
        adv_norm = (adv - adv.mean(dim=0, keepdim=True)) / (adv.std(dim=0, keepdim=True) + 1e-8)
        adv_flat = adv_norm.reshape(T * N)

        # critic 타겟: 에이전트별 return의 평균 [T]
        ret_target = ret.mean(dim=-1)

        # ── Fix 5: 크리틱 전용 업데이트 (n_critic_epochs) ─────────────────────
        # 크리틱이 비정상 타깃(변화하는 정책)을 따라잡을 수 있도록 더 많은 epoch 부여.
        critic_losses = []
        for _ in range(self.n_critic_epochs):
            self.critic_optimizer.zero_grad()
            value_pred = self.critic(global_obs)                         # [T]
            critic_loss = F.mse_loss(value_pred, ret_target)
            if not torch.isfinite(critic_loss):
                break
            critic_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
            self.critic_optimizer.step()
            critic_losses.append(critic_loss.item())

        # ── 엑터 전용 업데이트 (n_epochs) ─────────────────────────────────────
        actor_losses, entropies = [], []
        for _ in range(self.n_epochs):
            self.actor_optimizer.zero_grad()

            new_lp, entropy = self.actor.evaluate(obs_flat, acts_flat)   # [T*N]

            # NaN weights → NaN log_prob: weights 오염 전파 차단
            if not torch.isfinite(new_lp).all():
                break

            # log_ratio clamp: negative adv에서 PPO clip이 무력화되는 문제 방지
            # exp(63) = 2.9e27 같은 ratio explosion이 대신 exp(5)=148로 제한됨
            log_ratio  = (new_lp - old_lp_flat.detach()).clamp(-5.0, 5.0)
            ratio      = log_ratio.exp()
            clip_r     = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
            actor_loss = -torch.min(ratio * adv_flat, clip_r * adv_flat).mean()

            entropy_loss = -self.entropy_coeff * entropy.mean()
            loss = actor_loss + entropy_loss

            if not torch.isfinite(loss):
                break

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.max_grad_norm,
            )
            if torch.isfinite(grad_norm):
                self.actor_optimizer.step()

            actor_losses.append(actor_loss.item())
            entropies.append(entropy.mean().item())

        if not actor_losses and not critic_losses:
            return {"actor_loss": 0.0, "critic_loss": 0.0, "entropy": 0.0}

        return {
            "actor_loss":  float(np.mean(actor_losses))  if actor_losses  else 0.0,
            "critic_loss": float(np.mean(critic_losses)) if critic_losses else 0.0,
            "entropy":     float(np.mean(entropies))     if entropies     else 0.0,
        }

    # ──────────────────────────────────────────────────────────────────────────
    # Checkpoint
    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: str):
        torch.save({
            "actor":            self.actor.state_dict(),
            "critic":           self.critic.state_dict(),
            "actor_optimizer":  self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.actor_optimizer.load_state_dict(ckpt["actor_optimizer"])
        # 구버전 체크포인트 호환성 ("optimizer" 키)
        if "critic_optimizer" in ckpt:
            self.critic_optimizer.load_state_dict(ckpt["critic_optimizer"])
