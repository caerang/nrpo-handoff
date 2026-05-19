"""
NRPO 알고리즘 테스트 (Phase 4)

TDD: 구현 전 작성 → FAIL 확인 → 구현 → PASS 확인.

T4.1 — make_neighbor_graph: 이웃 그래프 생성 (full graph)
T4.2 — compute_nrpo_advantages: step-level 이웃 z-score, Graph Laplacian 동치
T4.3 — collect_parallel_rollouts rewards 키: 버퍼에 [G, T, N] step-level 보상 추가
T4.4 — NRPO.update(): step-level advantages [G, T, N] 직접 사용 (broadcast 없음)
T4.5 — train_nrpo.py smoke: 50 episodes 학습 완료 후 exit 0
"""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from src.algorithms.nrpo import (
    NRPO,
    compute_nrpo_advantages,
    make_neighbor_graph,
)
from src.algorithms.mappo import SharedActor
from src.algorithms.m2grpo import compute_episode_returns
from src.envs import VFormationEnv
from src.utils.parallel_envs import collect_parallel_rollouts


# ──────────────────────────────────────────────────────────────────────────────
# 공용 헬퍼
# ──────────────────────────────────────────────────────────────────────────────

def make_nrpo_buffer(G: int, T: int, N: int, obs_dim: int, act_dim: int) -> dict:
    """랜덤 값으로 채운 NRPO update용 버퍼. advantages는 [G, T, N]."""
    rng = np.random.default_rng(0)
    rewards = rng.standard_normal((G, T, N)).astype(np.float32)
    graph = make_neighbor_graph(N, "full")
    advantages = compute_nrpo_advantages(rewards, graph)
    return {
        "obs":        rng.standard_normal((G, T, N, obs_dim)).astype(np.float32),
        "actions":    rng.standard_normal((G, T, N, act_dim)).astype(np.float32),
        "log_probs":  rng.standard_normal((G, T, N)).astype(np.float32),
        "advantages": advantages,  # [G, T, N]
    }


# ──────────────────────────────────────────────────────────────────────────────
# T4.1 — make_neighbor_graph
# ──────────────────────────────────────────────────────────────────────────────

class TestMakeNeighborGraph:

    def test_full_graph_shape(self):
        """shape [N, N]."""
        g = make_neighbor_graph(3, "full")
        assert g.shape == (3, 3)

    def test_full_graph_no_self_loops(self):
        """대각선 = 0 (자기 자신은 이웃 아님)."""
        g = make_neighbor_graph(3, "full")
        np.testing.assert_array_equal(np.diag(g), [0, 0, 0])

    def test_full_graph_all_off_diagonal_one(self):
        """대각선 제외 전부 1."""
        g = make_neighbor_graph(3, "full")
        expected = np.ones((3, 3)) - np.eye(3)
        np.testing.assert_array_equal(g, expected)

    def test_full_graph_symmetric(self):
        """무향 그래프: A = A^T."""
        for n in [3, 5, 7]:
            g = make_neighbor_graph(n, "full")
            np.testing.assert_array_equal(g, g.T)

    def test_full_graph_n3_neighbor_count(self):
        """N=3 full graph에서 각 에이전트의 이웃 수 = 2."""
        g = make_neighbor_graph(3, "full")
        for i in range(3):
            assert int(g[i].sum()) == 2


# ──────────────────────────────────────────────────────────────────────────────
# T4.2 — compute_nrpo_advantages
# ──────────────────────────────────────────────────────────────────────────────

class TestComputeNrpoAdvantages:

    def test_output_shape(self):
        """[G, T, N] 입력 → [G, T, N] 출력."""
        rewards = np.random.default_rng(0).standard_normal((10, 100, 3)).astype(np.float32)
        graph = make_neighbor_graph(3, "full")
        adv = compute_nrpo_advantages(rewards, graph)
        assert adv.shape == (10, 100, 3)

    def test_step_level_not_episode_level(self):
        """step t=1에서 보상이 모두 0이면 advantage도 0 (step-level 계산)."""
        rewards = np.zeros((1, 2, 3), dtype=np.float32)
        rewards[0, 0] = [1.0, 2.0, 4.0]   # t=0: 다름
        rewards[0, 1] = [0.0, 0.0, 0.0]   # t=1: 모두 0
        graph = make_neighbor_graph(3, "full")
        adv = compute_nrpo_advantages(rewards, graph, eps=1e-8)
        # t=1: 이웃 보상 모두 0 → std=0, mean=0 → advantage≈0
        assert (np.abs(adv[0, 1]) < 1e-3).all()

    def test_numerator_equals_graph_laplacian(self):
        """핵심 이론 검증: 분자 r^i - μ^N(i) = (L_rw r)_i (full graph N=3).

        r = [1, 2, 4]:
          agent 0: 1 - (2+4)/2 = -2.0  /  std([2,4])=1.0  → -2.000
          agent 1: 2 - (1+4)/2 = -0.5  /  std([1,4])=1.5  → -0.333
          agent 2: 4 - (1+2)/2 = +2.5  /  std([1,2])=0.5  → +5.000
        """
        rewards = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)  # [G=1, T=1, N=3]
        graph = make_neighbor_graph(3, "full")
        adv = compute_nrpo_advantages(rewards, graph, eps=0.0)

        assert abs(adv[0, 0, 0] - (-2.0 / 1.0)) < 1e-5
        assert abs(adv[0, 0, 1] - (-0.5 / 1.5)) < 1e-4
        assert abs(adv[0, 0, 2] - ( 2.5 / 0.5)) < 1e-5

    def test_axis_neighbor_not_env(self):
        """비교 축이 이웃(에이전트) 축임을 검증.

        모든 에이전트가 동일 보상 → advantage ≈ 0 (이웃과 차이 없음).
        """
        rewards = np.ones((5, 10, 3), dtype=np.float32)
        graph = make_neighbor_graph(3, "full")
        adv = compute_nrpo_advantages(rewards, graph, eps=1e-8)
        assert (np.abs(adv) < 1e-3).all()

    def test_std_zero_no_nan(self):
        """std=0 케이스: NaN/Inf 없음. 크기는 PPO log_ratio clamp(-5,5)로 제어.

        에이전트 보상이 이웃 평균과 다르면 advantage는 큰 유한수(정상 동작).
        에이전트 보상도 이웃과 동일하면 advantage ≈ 0.
        """
        # 케이스 A: r^0=1.0, 이웃 r^1=r^2=3.0 → std=0, 분자=-2.0 → 큰 유한수
        rewards_diff = np.array([[[1.0, 3.0, 3.0]]], dtype=np.float32)
        graph = make_neighbor_graph(3, "full")
        adv_diff = compute_nrpo_advantages(rewards_diff, graph, eps=1e-8)
        assert np.isfinite(adv_diff).all(), "NaN/Inf should not appear even when std=0"

        # 케이스 B: 모든 에이전트 보상 동일 → 분자=0, std=0 → advantage=0/ε≈0
        rewards_same = np.array([[[3.0, 3.0, 3.0]]], dtype=np.float32)
        adv_same = compute_nrpo_advantages(rewards_same, graph, eps=1e-8)
        assert np.isfinite(adv_same).all()
        assert (np.abs(adv_same) < 1e-3).all()

    def test_advantage_clipping_bounds_explosion(self):
        """std=0 케이스: adv_clip이 없으면 폭발, 있으면 bounded."""
        # agent 0의 이웃 {1,2}: r^1=r^2=3.0 → std=0 → raw z-score = -2e8
        rewards = np.array([[[1.0, 3.0, 3.0]]], dtype=np.float32)
        graph = make_neighbor_graph(3, "full")

        # adv_clip=0 (비활성): 폭발
        adv_raw = compute_nrpo_advantages(rewards, graph, eps=1e-8, adv_clip=0.0)
        assert abs(adv_raw[0, 0, 0]) > 1e6, "should explode without clipping"

        # adv_clip=5.0: clamp
        adv_clipped = compute_nrpo_advantages(rewards, graph, eps=1e-8, adv_clip=5.0)
        assert abs(adv_clipped[0, 0, 0]) <= 5.0 + 1e-6, "should be clipped to ±5"

        # 기본값(adv_clip=10.0): 정상 범위 값은 변경 없음
        rewards_normal = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)
        adv_default = compute_nrpo_advantages(rewards_normal, graph, eps=0.0, adv_clip=10.0)
        # adv[0,0,0]=-2.0, adv[0,0,1]≈-0.33, adv[0,0,2]=5.0 → 모두 [-10,10] 내
        assert abs(adv_default[0, 0, 0] - (-2.0)) < 1e-5   # 클리핑 없이 원래 값
        assert abs(adv_default[0, 0, 2] -   5.0)  < 1e-5

    def test_different_from_magrpo_axis(self):
        """NRPO(axis=neighbor)와 MAGRPO(axis=env)는 다른 결과를 냄.

        에이전트 간 보상은 다르지만 환경 간 보상이 같은 경우:
          → MAGRPO advantage ≈ 0 (환경 간 차이 없음)
          → NRPO advantage ≠ 0 (에이전트 간 차이 있음)
        """
        from src.algorithms.m2grpo import compute_magrpo_advantages

        # [G=5, T=10, N=3]: 모든 환경·step에서 에이전트별 보상이 같음
        # agent 0=1.0, agent 1=2.0, agent 2=3.0 (환경/step마다 동일)
        rewards_GxTxN = np.tile(
            np.array([[[1.0, 2.0, 3.0]]], dtype=np.float32), (5, 10, 1)
        )  # [5, 10, 3]

        graph = make_neighbor_graph(3, "full")
        nrpo_adv = compute_nrpo_advantages(rewards_GxTxN, graph, eps=1e-8)

        # MAGRPO는 episode return [G, N] 기준 — 환경 간 차이가 없으므로 ≈ 0
        returns_GxN = rewards_GxTxN.sum(axis=1)  # sum as proxy for return [G, N]
        magrpo_adv = compute_magrpo_advantages(returns_GxN)

        # NRPO: 에이전트 간 보상이 다르므로 advantage ≠ 0
        assert (np.abs(nrpo_adv) > 0.1).any(), "NRPO should detect inter-agent differences"
        # MAGRPO: 환경 간 return이 같으므로 advantage ≈ 0
        assert (np.abs(magrpo_adv) < 1e-3).all(), "MAGRPO should see no env difference"


# ──────────────────────────────────────────────────────────────────────────────
# T4.3 — collect_parallel_rollouts rewards 키
# ──────────────────────────────────────────────────────────────────────────────

class TestParallelRolloutsRewardsKey:

    def test_rewards_key_exists(self):
        """버퍼에 'rewards' 키가 있어야 한다."""
        envs = [VFormationEnv(n_agents=3, max_steps=10, seed=s) for s in range(3)]
        actor = SharedActor(obs_dim=14, act_dim=2)
        buf = collect_parallel_rollouts(
            actor, envs, obs_rms=None, device=torch.device("cpu")
        )
        assert "rewards" in buf, "'rewards' key missing from buffer"

    def test_rewards_shape(self):
        """rewards shape = [G, T, N]."""
        G, T, N = 3, 10, 3
        envs = [VFormationEnv(n_agents=N, max_steps=T, seed=s) for s in range(G)]
        actor = SharedActor(obs_dim=14, act_dim=2)
        buf = collect_parallel_rollouts(
            actor, envs, obs_rms=None, device=torch.device("cpu")
        )
        assert buf["rewards"].shape == (G, T, N), \
            f"expected ({G}, {T}, {N}), got {buf['rewards'].shape}"

    def test_rewards_consistent_with_returns(self):
        """rewards를 discount 누산하면 returns와 일치."""
        G, T, N = 3, 10, 3
        envs = [VFormationEnv(n_agents=N, max_steps=T, seed=s) for s in range(G)]
        actor = SharedActor(obs_dim=14, act_dim=2)
        buf = collect_parallel_rollouts(
            actor, envs, obs_rms=None, device=torch.device("cpu"), gamma=0.99
        )
        for j in range(G):
            R_manual = compute_episode_returns(buf["rewards"][j], gamma=0.99)
            np.testing.assert_allclose(R_manual, buf["returns"][j], rtol=1e-5,
                                       err_msg=f"env {j}: rewards→returns mismatch")

    def test_existing_keys_unchanged(self):
        """rewards 키 추가가 기존 키(returns, obs, actions 등)를 깨지 않는다."""
        envs = [VFormationEnv(n_agents=3, max_steps=10, seed=s) for s in range(2)]
        actor = SharedActor(obs_dim=14, act_dim=2)
        buf = collect_parallel_rollouts(
            actor, envs, obs_rms=None, device=torch.device("cpu")
        )
        for key in ("returns", "obs", "raw_obs", "actions", "log_probs", "formation_errors"):
            assert key in buf, f"existing key '{key}' missing"


# ──────────────────────────────────────────────────────────────────────────────
# T4.4 — NRPO.update()
# ──────────────────────────────────────────────────────────────────────────────

class TestNRPOUpdate:

    def test_update_returns_finite_losses(self):
        """랜덤 버퍼로 update 1회 → loss가 유한수."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, G=10, n_epochs=2)
        buf = make_nrpo_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
        stats = agent.update(buf)
        assert np.isfinite(stats["actor_loss"])
        assert np.isfinite(stats["entropy"])

    def test_advantages_shape_is_step_level(self):
        """NRPO advantages는 [G, T, N] — M²GRPO의 [G, N]과 달리 broadcast 불필요."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, G=5, n_epochs=1)
        buf = make_nrpo_buffer(G=5, T=10, N=3, obs_dim=14, act_dim=2)
        # advantages shape 검증
        assert buf["advantages"].shape == (5, 10, 3), \
            f"expected (5, 10, 3), got {buf['advantages'].shape}"
        # exception 없이 update 통과
        agent.update(buf)

    def test_actor_parameters_change_after_update(self):
        """update 후 actor 파라미터가 실제로 변경됨."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, G=10, n_epochs=4)
        params_before = [p.clone() for p in agent.actor.parameters()]
        buf = make_nrpo_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
        agent.update(buf)
        changed = any(
            not torch.equal(b, a)
            for b, a in zip(params_before, agent.actor.parameters())
        )
        assert changed, "actor parameters did not change after update"

    def test_no_critic(self):
        """NRPO는 critic이 없다 (critic-free 설계)."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3, neighbor_graph=graph)
        assert not hasattr(agent, "critic")

    def test_save_load_roundtrip(self, tmp_path):
        """저장 후 로드 시 actor 파라미터 동일."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3, neighbor_graph=graph)
        path = str(tmp_path / "nrpo.pt")
        agent.save(path)
        agent2 = NRPO(obs_dim=14, act_dim=2, n_agents=3, neighbor_graph=graph)
        agent2.load(path)
        for p1, p2 in zip(agent.actor.parameters(), agent2.actor.parameters()):
            assert torch.equal(p1, p2)


# ──────────────────────────────────────────────────────────────────────────────
# T4.5 — train_nrpo.py smoke test
# ──────────────────────────────────────────────────────────────────────────────

class TestTrainNRPOSmoke:

    def test_training_smoke_50_episodes(self, tmp_path):
        """50 episodes 학습 → exit 0."""
        result = subprocess.run(
            [
                sys.executable, "src/train_nrpo.py",
                "--n_episodes", "50",
                "--seed", "0",
                "--G", "3",
                "--save_dir", str(tmp_path / "smoke_nrpo"),
            ],
            capture_output=True,
            timeout=180,
            cwd=os.path.dirname(os.path.abspath(__file__)) + "/..",
        )
        assert result.returncode == 0, (
            f"train_nrpo.py exited with {result.returncode}\n"
            f"stderr: {result.stderr.decode()[-2000:]}"
        )
