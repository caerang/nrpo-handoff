"""
M²GRPO 알고리즘 테스트 (Phase 3)

TDD: 각 테스트는 구현 전에 작성되어 FAIL을 먼저 확인한다.

T3.1 — compute_episode_returns: 에피소드 discounted return 계산
T3.2 — compute_magrpo_advantages: G개 환경 기준 열(column) 방향 z-score
T3.3 — M2GRPO.update(): PPO-clip forward/backward, episode-level advantage broadcast
T3.4 — collect_parallel_rollouts(): G개 환경 병렬 rollout 버퍼 형태
T3.5 — train_m2grpo.py smoke: 50 episodes 학습 완료 후 exit 0
"""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from src.algorithms.m2grpo import M2GRPO, compute_episode_returns, compute_magrpo_advantages
from src.algorithms.mappo import SharedActor
from src.envs import VFormationEnv
from src.utils.parallel_envs import collect_parallel_rollouts


# ──────────────────────────────────────────────────────────────────────────────
# 공용 헬퍼
# ──────────────────────────────────────────────────────────────────────────────

def make_random_buffer(G: int, T: int, N: int, obs_dim: int, act_dim: int) -> dict:
    """랜덤 값으로 채운 M2GRPO update용 버퍼."""
    rng = np.random.default_rng(0)
    returns = rng.standard_normal((G, N)).astype(np.float32)
    advantages = compute_magrpo_advantages(returns)
    return {
        "obs":        rng.standard_normal((G, T, N, obs_dim)).astype(np.float32),
        "actions":    rng.standard_normal((G, T, N, act_dim)).astype(np.float32),
        "log_probs":  rng.standard_normal((G, T, N)).astype(np.float32),
        "advantages": advantages,   # [G, N]  episode-level
    }


# ──────────────────────────────────────────────────────────────────────────────
# T3.1 — compute_episode_returns
# ──────────────────────────────────────────────────────────────────────────────

class TestComputeEpisodeReturns:

    def test_single_agent_geometric_sum(self):
        """r=[1,1,1], γ=0.9 → R = 1 + 0.9 + 0.81 = 2.71"""
        rewards = np.array([[1.0], [1.0], [1.0]], dtype=np.float32)  # [T=3, N=1]
        R = compute_episode_returns(rewards, gamma=0.9)
        assert R.shape == (1,)
        assert abs(R[0] - 2.71) < 1e-5

    def test_multi_agent_independent_accumulation(self):
        """N=3, T=2: 에이전트별로 독립 누산."""
        rewards = np.array([[1.0, 2.0, 0.0],
                            [0.5, 0.5, 1.0]], dtype=np.float32)  # [T=2, N=3]
        R = compute_episode_returns(rewards, gamma=0.99)
        assert R.shape == (3,)
        # agent 0: 1.0 + 0.99 * 0.5 = 1.495
        assert abs(R[0] - (1.0 + 0.99 * 0.5)) < 1e-5
        # agent 2: 0.0 + 0.99 * 1.0 = 0.99
        assert abs(R[2] - 0.99) < 1e-5

    def test_gamma_zero_returns_first_reward(self):
        """γ=0이면 첫 step 보상만 반환."""
        rewards = np.array([[3.0, -1.0], [7.0, 2.0]], dtype=np.float32)  # [T=2, N=2]
        R = compute_episode_returns(rewards, gamma=0.0)
        assert abs(R[0] - 3.0) < 1e-5
        assert abs(R[1] - (-1.0)) < 1e-5


# ──────────────────────────────────────────────────────────────────────────────
# T3.2 — compute_magrpo_advantages
# ──────────────────────────────────────────────────────────────────────────────

class TestComputeMagrpoAdvantages:

    def test_output_shape(self):
        """[G, N] 입력 → [G, N] 출력."""
        returns = np.random.default_rng(0).standard_normal((10, 3)).astype(np.float32)
        adv = compute_magrpo_advantages(returns)
        assert adv.shape == (10, 3)

    def test_per_agent_mean_zero_std_one(self):
        """각 에이전트 열(axis=0)의 mean≈0, std≈1."""
        rng = np.random.default_rng(42)
        returns = rng.standard_normal((10, 3)).astype(np.float32)
        adv = compute_magrpo_advantages(returns)
        for i in range(3):
            assert abs(adv[:, i].mean()) < 1e-5, f"agent {i} mean != 0"
            assert abs(adv[:, i].std() - 1.0) < 0.1, f"agent {i} std != 1"

    def test_axis_direction_column_not_row(self):
        """정규화 축이 axis=0(환경 축)임을 검증.

        에이전트 0의 return이 모든 환경에서 동일하면 advantage=0.
        에이전트 1, 2는 환경마다 다른 return → advantage에 분산이 있어야 함.
        """
        returns = np.tile(
            np.array([[1.0, 2.0, 3.0]], dtype=np.float32), (10, 1)
        )  # [G=10, N=3], 모든 환경에서 동일
        returns[:, 0] = 5.0   # agent 0: 모든 환경에서 동일 return (std=0)
        returns[:, 1] = np.arange(10, dtype=np.float32)  # agent 1: 환경마다 다름
        adv = compute_magrpo_advantages(returns)
        # agent 0: std=0 → advantage ≈ 0
        assert (np.abs(adv[:, 0]) < 1e-3).all(), "agent 0 advantage should be 0 (std=0)"
        # agent 1: std>0 → advantage에 분산 있음
        assert adv[:, 1].std() > 0.01, "agent 1 advantage should vary across envs"

    def test_std_zero_handled_gracefully(self):
        """모든 에이전트가 모든 환경에서 동일 return → NaN 없이 advantage=0."""
        returns = np.ones((10, 3), dtype=np.float32)
        adv = compute_magrpo_advantages(returns)
        assert np.isfinite(adv).all()
        assert (np.abs(adv) < 1e-3).all()


# ──────────────────────────────────────────────────────────────────────────────
# T3.3 — M2GRPO.update()
# ──────────────────────────────────────────────────────────────────────────────

class TestM2GRPOUpdate:

    def test_update_returns_finite_losses(self):
        """랜덤 버퍼로 update 1회 → loss가 유한수."""
        agent = M2GRPO(obs_dim=14, act_dim=2, n_agents=3, G=10, n_epochs=2)
        buf = make_random_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
        stats = agent.update(buf)
        assert np.isfinite(stats["actor_loss"]), "actor_loss is not finite"
        assert np.isfinite(stats["entropy"]), "entropy is not finite"

    def test_episode_advantage_broadcast_to_steps(self):
        """episode-level advantage [G, N]가 T steps에 broadcast → shape mismatch 없음."""
        agent = M2GRPO(obs_dim=14, act_dim=2, n_agents=3, G=5, n_epochs=1)
        buf = make_random_buffer(G=5, T=10, N=3, obs_dim=14, act_dim=2)
        # exception이 발생하지 않으면 broadcast 성공
        agent.update(buf)

    def test_actor_parameters_change_after_update(self):
        """update 후 actor 파라미터가 실제로 변경됨."""
        agent = M2GRPO(obs_dim=14, act_dim=2, n_agents=3, G=10, n_epochs=4)
        params_before = [p.clone() for p in agent.actor.parameters()]
        buf = make_random_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
        agent.update(buf)
        params_after = list(agent.actor.parameters())
        changed = any(
            not torch.equal(b, a) for b, a in zip(params_before, params_after)
        )
        assert changed, "actor parameters did not change after update"

    def test_no_critic(self):
        """M2GRPO에 critic 파라미터가 없음 (critic-free 설계)."""
        agent = M2GRPO(obs_dim=14, act_dim=2, n_agents=3, G=10)
        assert not hasattr(agent, "critic"), "M2GRPO should not have a critic"

    def test_save_load_roundtrip(self, tmp_path):
        """저장 후 로드 시 actor 파라미터 동일."""
        agent = M2GRPO(obs_dim=14, act_dim=2, n_agents=3, G=10)
        path = str(tmp_path / "m2grpo.pt")
        agent.save(path)
        agent2 = M2GRPO(obs_dim=14, act_dim=2, n_agents=3, G=10)
        agent2.load(path)
        for p1, p2 in zip(agent.actor.parameters(), agent2.actor.parameters()):
            assert torch.equal(p1, p2)


# ──────────────────────────────────────────────────────────────────────────────
# T3.4 — collect_parallel_rollouts
# ──────────────────────────────────────────────────────────────────────────────

class TestCollectParallelRollouts:

    def test_buffer_shapes(self):
        """G=5, T=10, N=3 → 각 버퍼 키의 shape 검증."""
        G, T, N = 5, 10, 3
        envs = [VFormationEnv(n_agents=N, max_steps=T, seed=s) for s in range(G)]
        actor = SharedActor(obs_dim=14, act_dim=2)
        buf = collect_parallel_rollouts(actor, envs, obs_rms=None,
                                        device=torch.device("cpu"))
        assert buf["returns"].shape == (G, N),          f"returns shape: {buf['returns'].shape}"
        assert buf["obs"].shape == (G, T, N, 14),       f"obs shape: {buf['obs'].shape}"
        assert buf["actions"].shape == (G, T, N, 2),    f"actions shape: {buf['actions'].shape}"
        assert buf["log_probs"].shape == (G, T, N),     f"log_probs shape: {buf['log_probs'].shape}"

    def test_returns_finite(self):
        """rollout return 값이 모두 유한수."""
        G, T, N = 3, 10, 3
        envs = [VFormationEnv(n_agents=N, max_steps=T, seed=s) for s in range(G)]
        actor = SharedActor(obs_dim=14, act_dim=2)
        buf = collect_parallel_rollouts(actor, envs, obs_rms=None,
                                        device=torch.device("cpu"))
        assert np.isfinite(buf["returns"]).all(), "returns contain NaN/Inf"
        assert np.isfinite(buf["obs"]).all(), "obs contain NaN/Inf"

    def test_each_env_runs_independently(self):
        """G개 환경의 formation_errors가 서로 다를 수 있음 (seed가 달라서)."""
        G, T, N = 5, 20, 3
        envs = [VFormationEnv(n_agents=N, max_steps=T, seed=s) for s in range(G)]
        actor = SharedActor(obs_dim=14, act_dim=2)
        buf = collect_parallel_rollouts(actor, envs, obs_rms=None,
                                        device=torch.device("cpu"))
        # 5개 환경의 returns[j, 0]이 모두 동일하지는 않아야 함 (seed 다름)
        returns_agent0 = buf["returns"][:, 0]
        assert not (returns_agent0 == returns_agent0[0]).all(), \
            "all envs gave identical returns — env independence broken"


# ──────────────────────────────────────────────────────────────────────────────
# T3.5 — train_m2grpo.py smoke test
# ──────────────────────────────────────────────────────────────────────────────

class TestTrainM2GRPOSmoke:

    def test_training_smoke_50_episodes(self, tmp_path):
        """50 episodes 학습 → exit 0, returncode 확인."""
        result = subprocess.run(
            [
                sys.executable, "src/train_m2grpo.py",
                "--n_episodes", "50",
                "--seed", "0",
                "--G", "3",
                "--save_dir", str(tmp_path / "smoke_m2grpo"),
            ],
            capture_output=True,
            timeout=180,
            cwd=os.path.dirname(os.path.abspath(__file__)) + "/..",
        )
        assert result.returncode == 0, (
            f"train_m2grpo.py exited with {result.returncode}\n"
            f"stderr: {result.stderr.decode()[-2000:]}"
        )
