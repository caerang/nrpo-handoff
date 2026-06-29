"""
V-Formation Control Environment

N=3 에이전트 (리더 1 + 팔로워 2).
관측/행동/보상 설계는 docs/m2grpo-formation-baseline-tasks.md T1.1–T1.4 기준.

관측 (N=3 기준, dim=14):
  [pos_x, pos_y,          # 2  자기 위치
   vel_x, vel_y,          # 2  자기 속도
   goal_dx, goal_dy,      # 2  formation 목표까지 상대 위치
   nbr_dx × (N-1),        # 2*(N-1)  이웃 상대 위치
   nbr_dvx × (N-1)]       # 2*(N-1)  이웃 상대 속도

행동:  (fx, fy) ∈ [-1, 1]²  (연속 force)

보상:
  r^i = -λ₁·‖p^i - p^i*‖  (formation 오차)
       - λ₂·1[collision]    (충돌 페널티)
       + λ₃·vx^i            (전진 보상, 제자리 최적해 방지)
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Dict, List, Optional, Tuple


class VFormationEnv:
    """V-formation 환경.

    Formation offsets (리더 i=0 기준 상대 좌표, 이동 방향 = +x):
      N=3: leader(0,0) / F1(-1, +0.7) / F2(-1, -0.7)
      N=5: + F3(-2, +1.4) / F4(-2, -1.4)
      N=7: + F5(-3, +2.1) / F6(-3, -2.1)
      ...
    pair k (1-indexed): x = -k*1.0, y = ±k*0.7
    """

    @staticmethod
    def _build_v_offsets(n_agents: int) -> np.ndarray:
        """V-formation offset 배열 [N, 2] (agent0=리더=(0,0))."""
        offsets = [[0.0, 0.0]]  # leader
        pair, i = 1, 1
        while i < n_agents:
            offsets.append([-pair * 1.0,  pair * 0.7])   # 왼쪽
            i += 1
            if i < n_agents:
                offsets.append([-pair * 1.0, -pair * 0.7])  # 오른쪽
                i += 1
            pair += 1
        return np.array(offsets, dtype=np.float32)

    @staticmethod
    def _build_grid_offsets(n_agents: int, spacing: float = 0.7) -> np.ndarray:
        """near-square 격자 offset [N, 2] (agent0=(0,0), row-major; grid 그래프와 일치).

        agent a → (row, col)=(a//c, a%c), offset=(-col·s, -row·s) → 그래프-이웃이 곧 공간-이웃.
        """
        r = max(1, int(np.floor(np.sqrt(n_agents))))
        c = int(np.ceil(n_agents / r))
        offs = [[-(a % c) * spacing, -(a // c) * spacing] for a in range(n_agents)]
        return np.array(offs, dtype=np.float32)

    def __init__(
        self,
        n_agents: int = 3,
        max_steps: int = 100,
        dt: float = 0.1,
        world_size: float = 10.0,
        max_speed: float = 2.0,
        drag: float = 0.1,
        d_min: float = 0.3,           # 충돌 판정 거리
        lambda_formation: float = 1.0,
        lambda_collision: float = 5.0,
        lambda_forward: float = 0.1,
        lambda_disturbance: float = 0.0,  # >0: 공간-공통(common-mode) 보상 외란 강도 (제어 불가)
        formation: str = "v",          # "v" | "grid" (확장형 대형)
        graph_type: str = "full",      # 국소 관측 이웃 선택: "full"|"ring"|"grid"
        k_obs: Optional[int] = None,   # set이면 국소 관측(이웃 k개) → obs_dim=6+4k (N-무관)
        seed: Optional[int] = None,
    ):
        self.n_agents = n_agents
        self.max_steps = max_steps
        self.dt = dt
        self.world_size = world_size
        self.max_speed = max_speed
        self.drag = drag
        self.d_min = d_min
        self.lambda_formation = lambda_formation
        self.lambda_collision = lambda_collision
        self.lambda_forward = lambda_forward
        self.lambda_disturbance = lambda_disturbance

        # formation offsets (agent0=(0,0) 기준)
        self.formation = formation
        if formation == "v":
            self.formation_offsets = self._build_v_offsets(n_agents)
        elif formation == "grid":
            self.formation_offsets = self._build_grid_offsets(n_agents)
        else:
            raise ValueError(f"Unknown formation: '{formation}'. Supported: 'v', 'grid'.")

        # 관측 이웃: k_obs=None이면 전체 이웃(기존, N-비례), set이면 그래프 기반 국소 k이웃(N-무관)
        self.graph_type = graph_type
        self.k_obs = k_obs
        if k_obs is None:
            self.neighbor_graph = None
            self._obs_neighbors = None
            self.obs_dim = 2 + 2 + 2 + 2 * (n_agents - 1) + 2 * (n_agents - 1)
        else:
            from src.algorithms.nrpo import make_neighbor_graph  # 단일 출처(그래프 일치 보장)
            g = make_neighbor_graph(n_agents, graph_type)
            self.neighbor_graph = g
            # advantage 그래프와 *동일* 이웃을 관측에 사용 → 일관성. k_obs 초과 시 잘라냄.
            self._obs_neighbors = [list(np.where(g[i] > 0)[0][:k_obs]) for i in range(n_agents)]
            self.obs_dim = 6 + 4 * k_obs
        self.act_dim = 2

        self.rng = np.random.default_rng(seed)
        # 외란 전용 RNG (동역학 self.rng와 분리 → lambda_disturbance가 dynamics 불변)
        self.dist_rng = np.random.default_rng(None if seed is None else seed + 12345)

        # 상태
        self.positions: np.ndarray = np.zeros((n_agents, 2), dtype=np.float32)
        self.velocities: np.ndarray = np.zeros((n_agents, 2), dtype=np.float32)
        self.step_count: int = 0

    # ──────────────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None) -> Dict[int, np.ndarray]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.dist_rng = np.random.default_rng(seed + 12345)

        # 리더를 world 중심 근처 임의 위치에 배치
        leader_pos = self.rng.uniform(-2.0, 2.0, size=2).astype(np.float32)

        self.positions = np.zeros((self.n_agents, 2), dtype=np.float32)
        self.positions[0] = leader_pos
        for i in range(1, self.n_agents):
            # 팔로워: formation 목표 + 큰 노이즈로 초기화
            # ±0.5m → ±1.5m: 랜덤 policy가 이미 0.4m error 달성 (ceiling effect 방지)
            # 학습 목표: 1.1m → 0.5m (50%+ 감소)
            noise = self.rng.uniform(-1.5, 1.5, size=2).astype(np.float32)
            self.positions[i] = leader_pos + self.formation_offsets[i] + noise

        self.velocities = self.rng.uniform(-0.2, 0.2, size=(self.n_agents, 2)).astype(np.float32)
        self.step_count = 0

        return self._get_obs()

    def step(
        self,
        actions: Dict[int, np.ndarray],
    ) -> Tuple[Dict[int, np.ndarray], Dict[int, float], Dict[int, bool], Dict[int, dict]]:
        """
        actions: {agent_id: np.ndarray shape (2,)}, 값 범위 [-1, 1]
        returns: obs, rewards, dones, infos (모두 dict keyed by agent_id)
        """
        action_arr = np.stack(
            [np.clip(actions[i], -1.0, 1.0) for i in range(self.n_agents)],
            axis=0,
        ).astype(np.float32)

        # 속도 업데이트: v_{t+1} = v_t*(1-drag) + a_t*dt
        self.velocities = self.velocities * (1.0 - self.drag) + action_arr * self.dt

        # 최대 속도 클리핑
        speeds = np.linalg.norm(self.velocities, axis=1, keepdims=True)
        mask = speeds > self.max_speed
        self.velocities = np.where(mask, self.velocities / (speeds + 1e-8) * self.max_speed, self.velocities)

        # 위치 업데이트: p_{t+1} = p_t + v_t*dt
        self.positions = self.positions + self.velocities * self.dt

        # 경계 처리: 벽에 닿으면 위치 클리핑 + 해당 축 속도 0
        half = self.world_size / 2.0
        oob = np.abs(self.positions) > half
        self.positions = np.clip(self.positions, -half, half)
        self.velocities = np.where(oob, 0.0, self.velocities)

        self.step_count += 1
        done = self.step_count >= self.max_steps

        obs = self._get_obs()
        rewards = self._compute_rewards()
        dones = {i: done for i in range(self.n_agents)}
        infos = {i: {"formation_error": self._formation_errors()[i]} for i in range(self.n_agents)}

        return obs, rewards, dones, infos

    def render(
        self,
        ax: Optional[plt.Axes] = None,
        show: bool = True,
        save_path: Optional[str] = None,
        trajectory: Optional[List[np.ndarray]] = None,
    ) -> plt.Axes:
        """
        2D matplotlib 시각화.
        trajectory: list of positions arrays [(N,2), ...] 이전 스텝 경로
        """
        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(figsize=(7, 7))

        half = self.world_size / 2.0
        ax.set_xlim(-half, half)
        ax.set_ylim(-half, half)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
        ax.set_title(f"V-Formation  step={self.step_count}")

        # 경계 박스
        rect = patches.Rectangle(
            (-half, -half), self.world_size, self.world_size,
            linewidth=2, edgecolor="black", facecolor="none",
        )
        ax.add_patch(rect)

        # N개 에이전트에 맞게 색상·레이블 동적 생성
        _palette = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad", "#f39c12",
                    "#16a085", "#d35400", "#2c3e50"]
        colors = [_palette[i % len(_palette)] for i in range(self.n_agents)]
        labels = ["Leader (0)"] + [f"Follower {i}" for i in range(1, self.n_agents)]
        goals = self._get_formation_goals()

        # 경로
        if trajectory is not None:
            for step_pos in trajectory:
                for i in range(self.n_agents):
                    ax.plot(*step_pos[i], ".", color=colors[i], alpha=0.15, markersize=3)

        for i in range(self.n_agents):
            # 에이전트 현재 위치
            ax.scatter(*self.positions[i], c=colors[i], s=120, zorder=5, label=labels[i])
            # formation 목표 위치 (X 마커)
            ax.scatter(*goals[i], c=colors[i], s=60, marker="x", zorder=4, alpha=0.6)
            # 목표까지 점선
            ax.plot(
                [self.positions[i, 0], goals[i, 0]],
                [self.positions[i, 1], goals[i, 1]],
                c=colors[i], alpha=0.4, linestyle="--", linewidth=1,
            )
            # 속도 화살표
            if np.linalg.norm(self.velocities[i]) > 1e-3:
                ax.annotate(
                    "",
                    xy=self.positions[i] + self.velocities[i] * 0.5,
                    xytext=self.positions[i],
                    arrowprops=dict(arrowstyle="->", color=colors[i], lw=1.5),
                )

        ax.legend(loc="upper right", fontsize=9)

        if save_path:
            plt.tight_layout()
            plt.savefig(save_path, dpi=120, bbox_inches="tight")

        if show and created_fig:
            plt.tight_layout()
            plt.show()

        return ax

    # ──────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _get_formation_goals(self) -> np.ndarray:
        """각 에이전트의 절대 목표 위치 [N, 2] (리더 위치 기준 오프셋)."""
        return self.positions[0] + self.formation_offsets

    def _formation_errors(self) -> np.ndarray:
        """각 에이전트의 formation 오차 (목표까지 거리) [N]."""
        goals = self._get_formation_goals()
        return np.linalg.norm(self.positions - goals, axis=1)

    def _get_obs(self) -> Dict[int, np.ndarray]:
        obs = {}
        goals = self._get_formation_goals()
        zero2 = np.zeros(2, dtype=np.float32)

        for i in range(self.n_agents):
            parts = [
                self.positions[i],                         # 자기 위치 (2)
                self.velocities[i],                        # 자기 속도 (2)
                goals[i] - self.positions[i],              # goal 상대 위치 (2)
            ]
            if self.k_obs is None:
                # 기존: 전체 이웃 (N-비례)
                nbrs = [j for j in range(self.n_agents) if j != i]
                for j in nbrs:
                    parts.append(self.positions[j] - self.positions[i])
                for j in nbrs:
                    parts.append(self.velocities[j] - self.velocities[i])
            else:
                # 국소: 그래프 이웃 k개 (부족분 0-패딩) → 차원 N-무관
                nb = self._obs_neighbors[i]
                for s in range(self.k_obs):
                    parts.append(self.positions[nb[s]] - self.positions[i] if s < len(nb) else zero2)
                for s in range(self.k_obs):
                    parts.append(self.velocities[nb[s]] - self.velocities[i] if s < len(nb) else zero2)

            obs[i] = np.concatenate(parts).astype(np.float32)

        return obs

    def _compute_rewards(self) -> Dict[int, float]:
        rewards = {}
        errors = self._formation_errors()

        # 쌍별 거리 행렬 [N, N]
        diff = self.positions[:, None, :] - self.positions[None, :, :]  # [N, N, 2]
        pairwise_dist = np.linalg.norm(diff, axis=-1)                   # [N, N]
        np.fill_diagonal(pairwise_dist, np.inf)

        # 리더(i=0)의 formation error는 항상 0 (offset=(0,0)).
        # 리더가 팔로워를 무시하고 최대 속도로 전진하면 팔로워가 물리적으로 따라잡기 불가능.
        # → 리더 reward에 팔로워들의 평균 formation 오차를 반영해 속도 조절 인센티브 부여.
        mean_follower_error = float(np.mean(errors[1:]))

        for i in range(self.n_agents):
            if i == 0:
                # 리더: 자신의 error=0 대신 팔로워 평균 오차 사용
                r_formation = -self.lambda_formation * mean_follower_error
            else:
                r_formation = -self.lambda_formation * errors[i]

            # 충돌 페널티
            min_dist = pairwise_dist[i].min()
            r_collision = -self.lambda_collision if min_dist < self.d_min else 0.0

            # 전진 보상 (+x 방향 속도)
            r_forward = self.lambda_forward * self.velocities[i, 0]

            rewards[i] = float(r_formation + r_collision + r_forward)

        # 공간-공통(common-mode) 외란: 한 step에서 모든 에이전트에 동일 shock (제어 불가).
        # 별도 dist_rng → 동역학 불변. neighbor-relative는 이웃평균 빼기로 상쇄(robust),
        # self-baseline(G축)은 env마다 shock가 달라 swamp → 이론적 이중해리 검증용.
        if self.lambda_disturbance > 0.0:
            c = float(self.dist_rng.normal(0.0, 1.0)) * self.lambda_disturbance
            for i in range(self.n_agents):
                rewards[i] += c

        return rewards
