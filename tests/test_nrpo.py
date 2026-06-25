"""
NRPO 알고리즘 테스트 (Phase 4)

TDD: 구현 전 작성 → FAIL 확인 → 구현 → PASS 확인.

T4.1 — make_neighbor_graph: 이웃 그래프 생성 (full graph)
T4.2 — compute_nrpo_advantages: step-level 이웃 z-score, Graph Laplacian 동치
T4.3 — collect_parallel_rollouts rewards 키: 버퍼에 [G, T, N] step-level 보상 추가
T4.4 — NRPO.update(): step-level advantages [G, T, N] 직접 사용 (broadcast 없음)
T4.5 — train_nrpo.py smoke: 50 episodes 학습 완료 후 exit 0
T4.6 — KL regularization: ref_actor, update_reference, KL 페널티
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
# T5.1 — sparse local 그래프 (ring/grid) — trend-test(large-N + sparse) Phase 0
# ──────────────────────────────────────────────────────────────────────────────

class TestSparseNeighborGraphs:
    """large-N에서 이웃 수가 N과 무관하게 sparse 유지 → 국소 credit."""

    # --- ring ---
    def test_ring_shape_symmetric_no_selfloop(self):
        for n in [3, 5, 10, 100]:
            g = make_neighbor_graph(n, "ring")
            assert g.shape == (n, n)
            np.testing.assert_array_equal(g, g.T)          # 무향
            np.testing.assert_array_equal(np.diag(g), np.zeros(n))  # self-loop 없음

    def test_ring_degree_two_and_adjacency(self):
        n = 6
        g = make_neighbor_graph(n, "ring")
        for i in range(n):
            assert int(g[i].sum()) == 2                    # i±1
            assert g[i, (i - 1) % n] == 1 and g[i, (i + 1) % n] == 1

    # --- grid ---
    def test_grid_shape_symmetric_no_selfloop(self):
        for n in [4, 6, 9, 50, 100]:
            g = make_neighbor_graph(n, "grid")
            assert g.shape == (n, n)
            np.testing.assert_array_equal(g, g.T)
            np.testing.assert_array_equal(np.diag(g), np.zeros(n))

    def test_grid_degree_in_2_to_4(self):
        for n in [4, 9, 16, 50]:
            g = make_neighbor_graph(n, "grid")
            deg = g.sum(axis=1)
            assert deg.min() >= 2 and deg.max() <= 4       # 코너2·에지3·내부4

    def test_grid_2x2_known(self):
        """N=4 → 2×2 격자: 각 노드 이웃 2 (대각 제외 4-연결)."""
        g = make_neighbor_graph(4, "grid")
        for i in range(4):
            assert int(g[i].sum()) == 2

    def test_grid_connected(self):
        """격자는 연결 그래프 (BFS로 전체 도달)."""
        n = 50
        g = make_neighbor_graph(n, "grid")
        seen = {0}; stack = [0]
        while stack:
            u = stack.pop()
            for v in np.where(g[u] > 0)[0]:
                if v not in seen:
                    seen.add(int(v)); stack.append(int(v))
        assert len(seen) == n

    # --- scalability (핵심: 이웃 수가 N과 무관) ---
    def test_sparse_degree_independent_of_N(self):
        """N=10 vs N=1000: ring=2 고정, grid≤4 고정 (full은 N-1로 폭발)."""
        for gt, cap in [("ring", 2), ("grid", 4)]:
            for n in [10, 1000]:
                g = make_neighbor_graph(n, gt)
                assert g.sum(axis=1).max() <= cap

    def test_unknown_graph_type_raises(self):
        with pytest.raises(ValueError):
            make_neighbor_graph(5, "bogus")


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
# T4.7 — compute_nrpo_advantages return_stats (A3b SD 로깅)
# ──────────────────────────────────────────────────────────────────────────────

class TestNrpoAdvantageReturnStats:
    """A3b: 학습-시점 Signal Degradation 로깅용 stats 반환.

    return_stats=False(기본)는 기존대로 ndarray만 → 하위 호환.
    return_stats=True면 (ndarray, {nbr_sigma, adv_std}) 반환.
    """

    def test_default_returns_ndarray_only(self):
        """return_stats 미지정 → 반환 타입이 ndarray (기존 호출부 무영향)."""
        rewards = np.random.default_rng(0).standard_normal((4, 10, 3)).astype(np.float32)
        graph = make_neighbor_graph(3, "full")
        out = compute_nrpo_advantages(rewards, graph)
        assert isinstance(out, np.ndarray)
        assert out.shape == (4, 10, 3)

    def test_return_stats_false_explicit(self):
        """return_stats=False 명시 → ndarray만."""
        rewards = np.random.default_rng(1).standard_normal((4, 10, 3)).astype(np.float32)
        graph = make_neighbor_graph(3, "full")
        out = compute_nrpo_advantages(rewards, graph, return_stats=False)
        assert isinstance(out, np.ndarray)

    def test_return_stats_true_shape_and_keys(self):
        """return_stats=True → (ndarray, dict), keys = {nbr_sigma, adv_std}."""
        rewards = np.random.default_rng(2).standard_normal((4, 10, 3)).astype(np.float32)
        graph = make_neighbor_graph(3, "full")
        out = compute_nrpo_advantages(rewards, graph, return_stats=True)
        assert isinstance(out, tuple) and len(out) == 2
        adv, stats = out
        assert isinstance(adv, np.ndarray) and adv.shape == (4, 10, 3)
        assert {"nbr_sigma", "adv_std"} <= set(stats.keys())  # superset (sigma_mode가 키 추가)
        assert np.isfinite(stats["nbr_sigma"]) and np.isfinite(stats["adv_std"])

    def test_advantages_identical_with_and_without_stats(self):
        """return_stats가 advantage 값 자체를 바꾸지 않는다 (read-only)."""
        rewards = np.random.default_rng(3).standard_normal((5, 8, 3)).astype(np.float32)
        graph = make_neighbor_graph(3, "full")
        adv_plain = compute_nrpo_advantages(rewards, graph)
        adv_stats, _ = compute_nrpo_advantages(rewards, graph, return_stats=True)
        np.testing.assert_array_equal(adv_plain, adv_stats)

    def test_nbr_sigma_known_value(self):
        """손계산 검증: r=[1,2,4], full N=3.

        이웃 σ: agent0=std([2,4])=1.0, agent1=std([1,4])=1.5, agent2=std([1,2])=0.5
        nbr_sigma = mean over (i,G,T) = (1.0+1.5+0.5)/3 = 1.0
        """
        rewards = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)  # [G=1, T=1, N=3]
        graph = make_neighbor_graph(3, "full")
        _, stats = compute_nrpo_advantages(rewards, graph, eps=0.0, return_stats=True)
        assert abs(stats["nbr_sigma"] - 1.0) < 1e-5

    def test_adv_std_matches_returned_advantages(self):
        """stats['adv_std']가 반환된 advantages의 std와 일치."""
        rewards = np.random.default_rng(4).standard_normal((6, 12, 3)).astype(np.float32)
        graph = make_neighbor_graph(3, "full")
        adv, stats = compute_nrpo_advantages(rewards, graph, return_stats=True)
        assert abs(stats["adv_std"] - float(adv.std())) < 1e-5


# ──────────────────────────────────────────────────────────────────────────────
# T4.8 — sigma_mode (분모 교체: non-collapsing normalizer, Signal Degradation 완화)
# ──────────────────────────────────────────────────────────────────────────────

class TestNrpoSigmaMode:
    """분자(r−μ_N, 이웃-상대 신호)는 유지하고 분모만 교체.

    neighbor(기존): per-group 순간 σ_N → σ_N→0에서 노이즈 O(1) 증폭(SD).
    global/fixed: 붕괴하지 않는 스칼라 스케일 → σ_N→0에서도 advantage가 잔차 크기에 비례(작음).
    """

    def test_default_is_neighbor_and_backward_compatible(self):
        """기본값=neighbor, 기존 공식과 동일(하위호환)."""
        rewards = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)  # [G=1,T=1,N=3]
        g = make_neighbor_graph(3, "full")
        a_default = compute_nrpo_advantages(rewards, g, eps=0.0)
        a_neighbor = compute_nrpo_advantages(rewards, g, eps=0.0, sigma_mode="neighbor")
        np.testing.assert_array_equal(a_default, a_neighbor)
        assert abs(a_default[0, 0, 0] - (-2.0 / 1.0)) < 1e-5  # 기존 Laplacian z-score

    def test_global_mode_scalar_denominator(self):
        """global: 분모=전체 잔차 std(스칼라). 손계산 검증."""
        rewards = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)
        g = make_neighbor_graph(3, "full")
        # 잔차 = [1-3, 2-2.5, 4-1.5] = [-2, -0.5, 2.5], 전체 std = sqrt(10.5/3) = 1.8708
        adv, stats = compute_nrpo_advantages(rewards, g, eps=0.0, adv_clip=0.0,
                                             sigma_mode="global", return_stats=True)
        s = np.std([-2.0, -0.5, 2.5])
        assert abs(stats["resid_std"] - s) < 1e-4
        np.testing.assert_allclose(adv[0, 0], np.array([-2.0, -0.5, 2.5]) / s, atol=1e-4)

    def test_fixed_mode_constant_scale(self):
        """fixed: 분모=상수 sigma_scale."""
        rewards = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)
        g = make_neighbor_graph(3, "full")
        adv = compute_nrpo_advantages(rewards, g, eps=0.0, adv_clip=0.0,
                                      sigma_mode="fixed", sigma_scale=2.0)
        np.testing.assert_allclose(adv[0, 0], np.array([-2.0, -0.5, 2.5]) / 2.0, atol=1e-5)

    def test_fixed_requires_positive_scale(self):
        """fixed인데 sigma_scale 없음/음수 → ValueError."""
        rewards = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)
        g = make_neighbor_graph(3, "full")
        with pytest.raises(ValueError):
            compute_nrpo_advantages(rewards, g, sigma_mode="fixed", sigma_scale=None)
        with pytest.raises(ValueError):
            compute_nrpo_advantages(rewards, g, sigma_mode="fixed", sigma_scale=0.0)

    def test_fix_prevents_sigma_collapse_blowup(self):
        """★핵심: σ_N→0인 잘-형성 step에서 neighbor는 폭주(clip), fixed/global은 작게 유지.

        r=[0.02, 0, 0]: agent0 이웃{1,2}=[0,0] → σ_N=0, 잔차=0.02.
        neighbor: 0.02/ε → clip(adv_clip). fixed(scale=0.5): 0.02/0.5=0.04(작음).
        """
        rewards = np.array([[[0.02, 0.0, 0.0]]], dtype=np.float32)
        g = make_neighbor_graph(3, "full")
        a_nbr = compute_nrpo_advantages(rewards, g, eps=1e-8, adv_clip=10.0, sigma_mode="neighbor")
        a_fix = compute_nrpo_advantages(rewards, g, eps=1e-8, adv_clip=10.0,
                                        sigma_mode="fixed", sigma_scale=0.5)
        assert abs(a_nbr[0, 0, 0]) >= 9.99            # σ_N→0 → 증폭·clip
        assert abs(a_fix[0, 0, 0]) < 0.1              # 붕괴 안 함 → 작은 advantage (drift 억제)

    def test_unknown_mode_raises(self):
        rewards = np.zeros((1, 1, 3), dtype=np.float32)
        g = make_neighbor_graph(3, "full")
        with pytest.raises(ValueError):
            compute_nrpo_advantages(rewards, g, sigma_mode="bogus")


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

    def test_update_stats_include_sd_metrics(self):
        """A3b: update result에 {grad_norm, log_std, adv_std} 포함 + 전부 유한수."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, G=10, n_epochs=2)
        buf = make_nrpo_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
        stats = agent.update(buf)
        for key in ("grad_norm", "log_std", "adv_std"):
            assert key in stats, f"'{key}' missing from update stats"
            assert np.isfinite(stats[key]), f"'{key}' should be finite, got {stats[key]}"

    def test_update_adv_std_matches_buffer(self):
        """result['adv_std']가 입력 버퍼 advantages의 std와 일치."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, G=5, n_epochs=1)
        buf = make_nrpo_buffer(G=5, T=20, N=3, obs_dim=14, act_dim=2)
        stats = agent.update(buf)
        assert abs(stats["adv_std"] - float(buf["advantages"].std())) < 1e-4

    def test_update_log_std_matches_clamped_actor(self):
        """result['log_std']가 actor.log_std의 clamp(-3,0.5) 평균(실제 사용 σ 기준)."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, G=5, n_epochs=1)
        buf = make_nrpo_buffer(G=5, T=20, N=3, obs_dim=14, act_dim=2)
        stats = agent.update(buf)
        expected = float(agent.actor.log_std.detach().clamp(-3.0, 0.5).mean())
        assert abs(stats["log_std"] - expected) < 1e-5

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


# ──────────────────────────────────────────────────────────────────────────────
# T4.6 — KL regularization
# ──────────────────────────────────────────────────────────────────────────────

class TestKLRegularization:

    def test_nrpo_has_ref_actor_when_kl_nonzero(self):
        """kl_coeff > 0이면 ref_actor 속성이 있다."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, kl_coeff=0.01)
        assert hasattr(agent, "ref_actor"), "ref_actor should exist when kl_coeff > 0"

    def test_update_reference_copies_weights(self):
        """update_reference() 호출 후 ref_actor 파라미터 = 현재 actor 파라미터."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, kl_coeff=0.01)
        # actor를 업데이트해서 ref와 다르게 만들기
        buf = make_nrpo_buffer(G=5, T=10, N=3, obs_dim=14, act_dim=2)
        agent.update(buf)  # actor 변경됨
        # ref_actor는 아직 초기값 — actor와 다름
        actor_params  = [p.clone() for p in agent.actor.parameters()]
        ref_params_old = [p.clone() for p in agent.ref_actor.parameters()]
        # 적어도 일부 파라미터는 달라야 함 (업데이트 후)
        # (update가 아무것도 안 했을 수도 있으므로 update_reference 동작만 검증)
        agent.update_reference()
        for p_actor, p_ref in zip(agent.actor.parameters(), agent.ref_actor.parameters()):
            assert torch.equal(p_actor, p_ref), "ref_actor should match actor after update_reference()"

    def test_kl_loss_included_in_stats(self):
        """kl_coeff > 0이면 update stats에 'kl_loss' 키가 포함된다."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, kl_coeff=0.01, n_epochs=2)
        buf = make_nrpo_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
        stats = agent.update(buf)
        assert "kl_loss" in stats, "kl_loss should be in stats when kl_coeff > 0"
        assert np.isfinite(stats["kl_loss"])

    def test_kl_coeff_zero_no_kl_in_stats(self):
        """kl_coeff = 0이면 stats에 kl_loss가 없거나 0."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, kl_coeff=0.0, n_epochs=2)
        buf = make_nrpo_buffer(G=10, T=100, N=3, obs_dim=14, act_dim=2)
        stats = agent.update(buf)
        # kl_loss가 없거나 0에 가까워야 함
        kl = stats.get("kl_loss", 0.0)
        assert abs(kl) < 1e-8, f"kl_loss should be ~0 when kl_coeff=0, got {kl}"

    def test_kl_anchors_log_std_near_ref(self):
        """동일 버퍼로 반복 update 시 kl_coeff↑ → log_std가 초기값에서 덜 벗어난다.

        KL reg의 핵심 역할: 좋은 정책(ref)에서 drift 방지.
        동일 배치 반복 사용 → 일관된 gradient 방향 → log_std 변화량 비교 가능.
        """
        graph = make_neighbor_graph(3, "full")

        agent_low  = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                          neighbor_graph=graph, kl_coeff=0.0, n_epochs=5,
                          lr=1e-2)
        agent_high = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                          neighbor_graph=graph, kl_coeff=5.0, n_epochs=5,
                          lr=1e-2)
        agent_high.actor.load_state_dict(agent_low.actor.state_dict())
        agent_high.ref_actor.load_state_dict(agent_low.actor.state_dict())

        log_std_init = agent_low.actor.log_std.clone().detach()
        # 동일 버퍼 15회 반복: 일관된 방향으로 log_std를 밀어냄
        buf = make_nrpo_buffer(G=10, T=50, N=3, obs_dim=14, act_dim=2)
        for _ in range(15):
            agent_low.update(buf)
            agent_high.update(buf)

        delta_low  = (agent_low.actor.log_std  - log_std_init).abs().mean().item()
        delta_high = (agent_high.actor.log_std - log_std_init).abs().mean().item()

        assert delta_high < delta_low, (
            f"High kl_coeff should anchor log_std near ref: "
            f"delta_low={delta_low:.4f}, delta_high={delta_high:.4f}"
        )

    def test_save_load_preserves_ref_actor(self, tmp_path):
        """저장·로드 후 ref_actor 파라미터가 보존된다."""
        graph = make_neighbor_graph(3, "full")
        agent = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                     neighbor_graph=graph, kl_coeff=0.01)
        # ref_actor를 actor와 다르게 만들기
        buf = make_nrpo_buffer(G=5, T=10, N=3, obs_dim=14, act_dim=2)
        agent.update(buf)
        path = str(tmp_path / "nrpo_kl.pt")
        agent.save(path)
        agent2 = NRPO(obs_dim=14, act_dim=2, n_agents=3,
                      neighbor_graph=graph, kl_coeff=0.01)
        agent2.load(path)
        for p1, p2 in zip(agent.ref_actor.parameters(), agent2.ref_actor.parameters()):
            assert torch.equal(p1, p2), "ref_actor params should be preserved after load"

    def test_kl_smoke_train(self, tmp_path):
        """kl_coeff > 0으로 50 episodes 학습 → exit 0."""
        result = subprocess.run(
            [
                sys.executable, "src/train_nrpo.py",
                "--n_episodes", "50", "--seed", "0", "--G", "3",
                "--kl_coeff", "0.01",
                "--save_dir", str(tmp_path / "smoke_kl"),
            ],
            capture_output=True, timeout=180,
            cwd=os.path.dirname(os.path.abspath(__file__)) + "/..",
        )
        assert result.returncode == 0, (
            f"KL smoke test failed: {result.stderr.decode()[-2000:]}"
        )
