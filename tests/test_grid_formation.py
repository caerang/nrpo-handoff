"""Grid formation + 국소 관측 env 확장 테스트 (trend-test Phase 0.2).

- 하위호환: 기본(v, full, k_obs=None)은 기존 obs_dim 유지.
- grid 대형: agent0=(0,0), 확장형.
- 국소 관측(k_obs): obs_dim = 6+4k (N-무관) → 대규모 확장 가능.
- 일관성: 관측 이웃 == make_neighbor_graph(N, graph_type).
"""
import os, sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
from src.envs import VFormationEnv
from src.algorithms.nrpo import make_neighbor_graph


class TestBackwardCompat:
    def test_default_unchanged(self):
        """기본값(v/full/k_obs=None) → 기존 obs_dim=6+4(N-1), 동작 동일."""
        env = VFormationEnv(n_agents=5, max_steps=10, seed=0)
        assert env.obs_dim == 6 + 4 * (5 - 1)          # 22
        assert env.k_obs is None and env.formation == "v"
        obs = env.reset()
        assert obs[0].shape == (env.obs_dim,)
        o, r, d, info = env.step({i: np.zeros(2, np.float32) for i in range(5)})
        assert o[0].shape == (env.obs_dim,)


class TestGridFormation:
    def test_grid_offsets_agent0_origin_and_shape(self):
        env = VFormationEnv(n_agents=9, formation="grid", seed=0)
        assert env.formation_offsets.shape == (9, 2)
        np.testing.assert_array_equal(env.formation_offsets[0], [0.0, 0.0])  # agent0 기준
        # 3x3 격자: 서로 다른 슬롯
        assert len({tuple(o) for o in env.formation_offsets}) == 9

    def test_unknown_formation_raises(self):
        with pytest.raises(ValueError):
            VFormationEnv(n_agents=4, formation="bogus")


class TestLocalObservation:
    def test_local_obs_dim_is_N_independent(self):
        """k_obs=4면 obs_dim=6+16=22 — N과 무관."""
        for n in [10, 50, 100]:
            env = VFormationEnv(n_agents=n, formation="grid", graph_type="grid",
                                k_obs=4, max_steps=5, seed=0)
            assert env.obs_dim == 6 + 4 * 4
            obs = env.reset()
            assert obs[0].shape == (22,) and obs[n - 1].shape == (22,)

    def test_local_obs_neighbors_match_graph(self):
        """관측에 쓰는 이웃 == make_neighbor_graph(grid)의 이웃 (k_obs 절단)."""
        n, k = 16, 4
        env = VFormationEnv(n_agents=n, formation="grid", graph_type="grid", k_obs=k, seed=0)
        g = make_neighbor_graph(n, "grid")
        for i in range(n):
            expected = list(np.where(g[i] > 0)[0][:k])
            assert env._obs_neighbors[i] == expected

    def test_local_obs_zero_padding_for_corner(self):
        """이웃 < k_obs인 코너 노드는 0-패딩 (obs 길이 일정)."""
        env = VFormationEnv(n_agents=9, formation="grid", graph_type="grid", k_obs=4, seed=0)
        obs = env.reset()
        # 3x3 격자 코너(agent0)는 이웃 2개 → rel_pos 슬롯 2개는 0
        a0 = obs[0]
        assert a0.shape == (22,)
        # 슬롯 구조: [pos2,vel2,goal2, rel_pos(4*2), rel_vel(4*2)]; 코너는 마지막 2개 rel_pos 슬롯=0
        rel_pos = a0[6:14].reshape(4, 2)
        assert np.allclose(rel_pos[2], 0) and np.allclose(rel_pos[3], 0)

    def test_large_N_runs(self):
        """N=100 grid + 국소관측 → reset/step 에러 없음 (확장성)."""
        env = VFormationEnv(n_agents=100, formation="grid", graph_type="grid",
                            k_obs=4, max_steps=3, seed=0)
        env.reset()
        o, r, d, info = env.step({i: np.zeros(2, np.float32) for i in range(100)})
        assert len(o) == 100 and o[0].shape == (22,)
