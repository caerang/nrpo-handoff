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

import copy
import numpy as np
import torch
from typing import Dict

from src.algorithms.mappo import SharedActor


# ──────────────────────────────────────────────────────────────────────────────
# 이웃 그래프
# ──────────────────────────────────────────────────────────────────────────────

def _ring_graph(n: int) -> np.ndarray:
    """1D 링: 각 i가 i±1 (mod n)과 연결 → 차수 2 (n≥3). N-무관 sparse."""
    A = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        A[i, (i - 1) % n] = 1.0
        A[i, (i + 1) % n] = 1.0
    np.fill_diagonal(A, 0.0)  # n≤2 자기연결 방지
    return A


def _grid_dims(n: int) -> tuple[int, int]:
    """n개를 담는 near-square 격자 (rows ≤ cols). 마지막 행은 부분 채움 허용."""
    r = max(1, int(np.floor(np.sqrt(n))))
    c = int(np.ceil(n / r))
    return r, c


def _grid_graph(n: int) -> np.ndarray:
    """2D 격자 4-연결(상하좌우). 코너 2·에지 3·내부 4 → 차수 ≤ 4 (N-무관 sparse).

    에이전트는 row-major로 r×c 격자에 배치(인덱스 a → (a//c, a%c)). 존재하는 노드끼리만 연결.
    """
    r, c = _grid_dims(n)
    A = np.zeros((n, n), dtype=np.float32)
    for a in range(n):
        row, col = divmod(a, c)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = row + dr, col + dc
            if 0 <= nr < r and 0 <= nc < c:
                b = nr * c + nc
                if b < n:                 # 마지막 행 부분 채움 → 없는 노드 제외
                    A[a, b] = 1.0
                    A[b, a] = 1.0
    return A


def make_neighbor_graph(
    n_agents: int,
    graph_type: str = "full",
) -> np.ndarray:
    """인접 행렬 [N, N] 생성. 대각선=0 (자기 자신은 이웃 아님).

    graph_type:
      'full' — 모든 에이전트가 서로 이웃 (차수 N−1, 소규모/baseline)
      'ring' — 1D 링 (차수 2, N-무관 sparse)
      'grid' — 2D 격자 4-연결 (차수 ≤ 4, N-무관 sparse) ← large-N trend-test 기본
      (확장 예정: 'knn' — 타깃 위치 기반, env 통합 시 추가)
    """
    if graph_type == "full":
        return (np.ones((n_agents, n_agents), dtype=np.float32)
                - np.eye(n_agents, dtype=np.float32))
    if graph_type == "ring":
        return _ring_graph(n_agents)
    if graph_type == "grid":
        return _grid_graph(n_agents)
    raise ValueError(f"Unknown graph_type: '{graph_type}'. "
                     f"Supported: 'full', 'ring', 'grid'.")


# ──────────────────────────────────────────────────────────────────────────────
# NRPO 어드밴티지
# ──────────────────────────────────────────────────────────────────────────────

def compute_nrpo_advantages(
    rewards: np.ndarray,         # [G, T, N]  step-level (reward_scale 적용 후)
    neighbor_graph: np.ndarray,  # [N, N]     adjacency matrix
    eps: float = 1e-8,
    adv_clip: float = 10.0,      # z-score 계산 후 magnitude 클리핑 (0 = 비활성)
    return_stats: bool = False,  # A3b: True면 (advantages, stats) 반환
    sigma_mode: str = "neighbor",  # 분모 선택: 'neighbor'(기존)|'global'|'fixed'
    sigma_scale: float = None,     # 'fixed' 모드의 상수 스케일(>0)
    alpha: float = 1.0,            # A1: neighbor-mean 계수. 1.0=기존(common 제거), <1=부분 복원(공통 계수 1−α)
    signal_mode: str = "level",    # C1: 'level'=r(기존) | 'improvement'=Δr(시간차, backwards-credit 완화)
):                                # [G, T, N]  또는 (ndarray, dict)
    """NRPO step-level advantage: 이웃 에이전트 보상 대비 정규화.

    분자(이웃-상대 신호) r^i - μ^N(i) 는 모든 모드에서 동일(= L_rw 잔차).
    **분모만** sigma_mode로 교체:
      - 'neighbor' (기존): per-(j,t,i) 이웃 순간 std σ_N. σ_N→0 시 노이즈를 O(1)로 증폭 → Signal Degradation.
      - 'global' : 전체 배치 잔차의 std(스칼라). per-group 붕괴 제거(배치 스케일).
      - 'fixed'  : 상수 sigma_scale(>0). 잔차와 *분리된* 스케일 → σ_N→0에서도 advantage가 잔차 크기에 비례(작음)
                   → drift 억제. (train 루프가 running EMA 스케일을 넘기면 PopArt식 동작.)
    분자만 라플라시안과 동치이던 한계가, 'global'/'fixed'에선 전체 advantage가 (스칼라)⁻¹·L_rw·r 로 깔끔해진다.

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

    # C1) 비교 신호 선택: level=r(기존) | improvement=Δr(시간차, t=0은 0)
    if signal_mode == "level":
        x = rewards
    elif signal_mode == "improvement":
        x = np.zeros_like(rewards)
        x[:, 1:, :] = rewards[:, 1:, :] - rewards[:, :-1, :]
    else:
        raise ValueError(f"Unknown signal_mode: '{signal_mode}'. "
                         f"Supported: 'level', 'improvement'.")

    # 1) 분자(이웃-상대 잔차)와 per-group σ_N 분리 계산
    #    A1) residual = x_i − α·μ_N(x) → 공통 성분 계수 (1−α) (α<1이면 common 부분 복원)
    residuals      = np.zeros_like(rewards)                      # [G, T, N]  x_i - α·μ_N
    sigma_neighbor = np.zeros((G, T, N), dtype=np.float64)       # per-(j,t,i) 이웃 std
    for i in range(N):
        nbr_idx = np.where(neighbor_graph[i] > 0)[0]   # [|N(i)|]
        nbr_x   = x[:, :, nbr_idx]                      # [G, T, |N(i)|]
        residuals[:, :, i]      = x[:, :, i] - alpha * nbr_x.mean(axis=-1)
        sigma_neighbor[:, :, i] = nbr_x.std(axis=-1)

    resid_std = float(residuals.std())  # 배치 잔차 스케일(붕괴 안 함 — 전 (j,t,i) 집계)

    # 2) sigma_mode로 분모만 선택
    if sigma_mode == "neighbor":
        denom = sigma_neighbor + eps                   # 기존: per-group 순간 std
        scale_used = float("nan")
    elif sigma_mode == "global":
        scale_used = resid_std
        denom = scale_used + eps                       # 배치 스칼라
    elif sigma_mode == "fixed":
        if sigma_scale is None or sigma_scale <= 0:
            raise ValueError("sigma_mode='fixed' requires sigma_scale > 0")
        scale_used = float(sigma_scale)
        denom = scale_used + eps                        # 상수(또는 train의 running EMA)
    else:
        raise ValueError(f"Unknown sigma_mode: '{sigma_mode}'. "
                         f"Supported: 'neighbor', 'global', 'fixed'.")

    advantages = residuals / denom
    if adv_clip > 0:
        advantages = np.clip(advantages, -adv_clip, adv_clip)
    advantages = advantages.astype(np.float32)

    if return_stats:
        stats = {
            "nbr_sigma":  float(sigma_neighbor.mean()),  # mean over (j,t,i) — SD 추적
            "adv_std":    float(advantages.std()),
            "resid_std":  resid_std,                     # running EMA 스케일 산출용
            "scale_used": scale_used,                    # 실제 사용 분모(global/fixed)
        }
        return advantages, stats

    return advantages


def compute_self_advantages(
    rewards: np.ndarray,         # [G, T, N]
    eps: float = 1e-8,
    adv_clip: float = 10.0,
    return_stats: bool = False,
    signal_mode: str = "level",
    self_level: str = "step",    # 'step'=per-(t,i) z-score | 'episode'=episode return z-score(=M²GRPO식)
):
    """self-baseline advantage (M²GRPO식 G축 비교, 이웃 아님) — 귀인/통제 실험.

    x = r(level) | Δr(improvement, t=0=0). G개 병렬 env 축으로 z-score.
      self_level='step'    : A[g,t,i] = (x − mean_g x)/(std_g + ε)  per-(t,i)  [dense step credit]
      self_level='episode' : R[g,i]=Σ_t x; A[g,i]=(R − mean_g R)/(std_g + ε), 전 step에 broadcast
                             → **train_nrpo 내부에서 step vs episode를 동일 KL·코드로 통제 비교**.

    'episode'+'level'은 train_nrpo로 돌리면 M²GRPO와 동일 advantage(단 KL=train 설정) → KL confound 통제용.
    """
    G, T, N = rewards.shape
    if signal_mode == "level":
        x = rewards
    elif signal_mode == "improvement":
        x = np.zeros_like(rewards)
        x[:, 1:, :] = rewards[:, 1:, :] - rewards[:, :-1, :]
    else:
        raise ValueError(f"Unknown signal_mode: '{signal_mode}'. "
                         f"Supported: 'level', 'improvement'.")

    if self_level == "step":
        mean_g = x.mean(axis=0, keepdims=True)          # [1, T, N]
        std_g  = x.std(axis=0, keepdims=True)
        advantages = (x - mean_g) / (std_g + eps)
        resid = x - mean_g
    elif self_level == "episode":
        R = x.sum(axis=1)                                # [G, N]  episode 집계
        mean_g = R.mean(axis=0, keepdims=True)          # [1, N]
        std_g  = R.std(axis=0, keepdims=True)
        A_ep = (R - mean_g) / (std_g + eps)             # [G, N]
        advantages = np.broadcast_to(A_ep[:, None, :], (G, T, N)).copy()
        resid = R - mean_g
    else:
        raise ValueError(f"Unknown self_level: '{self_level}'. Supported: 'step', 'episode'.")

    if adv_clip > 0:
        advantages = np.clip(advantages, -adv_clip, adv_clip)
    advantages = advantages.astype(np.float32)

    if return_stats:
        stats = {
            "nbr_sigma":  float("nan"),               # 이웃 없음
            "adv_std":    float(advantages.std()),
            "resid_std":  float(resid.std()),
            "scale_used": float(std_g.mean()),
        }
        return advantages, stats
    return advantages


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
        kl_coeff: float = 0.0,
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
        self.kl_coeff = kl_coeff
        self.device = torch.device(device)

        self.actor = SharedActor(obs_dim, act_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.actor.parameters(), lr=lr)

        # KL regularization: reference policy (초기값 = actor, 주기적으로 갱신)
        if kl_coeff > 0:
            self.ref_actor = copy.deepcopy(self.actor).to(self.device)
            for p in self.ref_actor.parameters():
                p.requires_grad_(False)  # ref는 gradient 불필요

    # ──────────────────────────────────────────────────────────────────────────
    # KL Reference Policy
    # ──────────────────────────────────────────────────────────────────────────

    def update_reference(self) -> None:
        """현재 actor의 파라미터를 ref_actor에 복사한다.

        train_nrpo.py에서 kl_ref_update_interval마다 호출.
        최근 좋은 정책으로 기준을 갱신해 Signal Degradation으로 인한 drift를 방지.
        """
        if self.kl_coeff > 0:
            self.ref_actor.load_state_dict(
                copy.deepcopy(self.actor.state_dict())
            )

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

        # KL 계산을 위해 ref_actor의 mean 미리 계산 (gradient 불필요)
        if self.kl_coeff > 0:
            with torch.no_grad():
                ref_dist = self.ref_actor._dist(obs_flat)
                ref_mean    = ref_dist.mean                        # [G*T*N, act_dim]
                ref_log_std = self.ref_actor.log_std.detach()      # [act_dim]
        else:
            ref_mean = ref_log_std = None

        actor_losses, entropies, kl_losses = [], [], []
        grad_norms = []   # A3b: Signal Degradation 추적 (gradient noise 증폭)
        for _ in range(self.n_epochs):
            self.optimizer.zero_grad()

            new_lp, entropy = self.actor.evaluate(obs_flat, acts_flat)  # [G*T*N]

            if not torch.isfinite(new_lp).all():
                break

            log_ratio  = (new_lp - old_lp_flat.detach()).clamp(-5.0, 5.0)
            ratio      = log_ratio.exp()
            clip_r     = ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps)
            actor_loss = -torch.min(ratio * adv_flat, clip_r * adv_flat).mean()

            # 분석적 KL(π_θ || π_ref) for Gaussian:
            #   KL = Σ_d [log(σ_ref/σ_θ) + (σ_θ²+(μ_θ-μ_ref)²)/(2σ_ref²) - 0.5]
            # log_std 항: Signal Degradation 방지 핵심 (σ가 0에 가까워지는 것을 억제)
            # mean 항: 정책 평균 drift 방지
            if self.kl_coeff > 0 and ref_mean is not None:
                cur_dist    = self.actor._dist(obs_flat)
                cur_mean    = cur_dist.mean                        # [G*T*N, act_dim]
                cur_log_std = self.actor.log_std                   # [act_dim]
                ref_var     = (2 * ref_log_std).exp()              # [act_dim]

                # log_std 기여: 0.5*(exp(2Δ)-1-2Δ) where Δ=log_std_θ - log_std_ref
                delta_ls = cur_log_std - ref_log_std
                kl_std   = (0.5 * (torch.exp(2 * delta_ls) - 1 - 2 * delta_ls)).mean()

                # mean 기여: (μ_θ-μ_ref)² / (2*σ_ref²)
                kl_mean  = ((cur_mean - ref_mean).pow(2) / (2 * ref_var + 1e-8)).mean()

                kl_div = kl_std + kl_mean
                kl_losses.append(kl_div.item())
            else:
                kl_div = torch.tensor(0.0, device=self.device)

            loss = actor_loss + self.kl_coeff * kl_div - self.entropy_coeff * entropy.mean()

            if not torch.isfinite(loss):
                break

            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                self.actor.parameters(), self.max_grad_norm
            )
            if torch.isfinite(grad_norm):
                grad_norms.append(float(grad_norm))
                self.optimizer.step()

            actor_losses.append(actor_loss.item())
            entropies.append(entropy.mean().item())

        # A3b SD 로깅: 입력 advantage의 std와 (clamp 적용된) 실제 사용 log_std.
        # adv는 update 인자에서 직접 계산 — RNG 미사용이라 학습에 무영향(read-only).
        adv_std = float(adv.std(unbiased=False).item())  # population std (numpy ddof=0와 일치)
        log_std_used = float(self.actor.log_std.detach().clamp(-3.0, 0.5).mean())
        grad_norm_mean = float(np.mean(grad_norms)) if grad_norms else 0.0

        if not actor_losses:
            result = {"actor_loss": 0.0, "entropy": 0.0}
        else:
            result = {
                "actor_loss": float(np.mean(actor_losses)),
                "entropy":    float(np.mean(entropies)),
            }

        result["grad_norm"] = grad_norm_mean
        result["log_std"]   = log_std_used
        result["adv_std"]   = adv_std

        if self.kl_coeff > 0:
            result["kl_loss"] = float(np.mean(kl_losses)) if kl_losses else 0.0

        return result

    # ──────────────────────────────────────────────────────────────────────────
    # Checkpoint
    # ──────────────────────────────────────────────────────────────────────────

    def save(self, path: str):
        data = {
            "actor":     self.actor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        if self.kl_coeff > 0:
            data["ref_actor"] = self.ref_actor.state_dict()
        torch.save(data, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.actor.load_state_dict(ckpt["actor"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if "ref_actor" in ckpt and self.kl_coeff > 0:
            self.ref_actor.load_state_dict(ckpt["ref_actor"])
