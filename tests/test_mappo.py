"""
MAPPO 알고리즘 테스트

Fix 2 (이슈 10): GAE에서 max_steps truncation을 terminal로 잘못 처리하던 버그 검증.
  - 이전 버그: done=True일 때 next_v=0, gae=0으로 초기화 → bootstrap value 무시
    → 마지막 step advantage = r - V (예: -0.5 - (-3.0) = +2.5, 잘못된 값)
  - 수정: if dones[t] 블록 제거 → next_value로 항상 bootstrap
    → 마지막 step advantage = r + gamma*next_value - V (예: ≈ -0.47, 올바른 값)
"""

import numpy as np
import pytest
import torch

from src.algorithms import MAPPO


@pytest.fixture
def mappo():
    return MAPPO(obs_dim=14, act_dim=2, n_agents=3, gamma=0.99, gae_lambda=0.95,
                 device="cpu")


class TestGAETruncationFix:
    """Fix 2 — GAE truncation bootstrap 회귀 테스트."""

    def test_last_step_uses_bootstrap_not_zero(self, mappo):
        """done=True인 마지막 step에서 next_value로 bootstrap해야 한다.

        설정: T=5, r=-0.5/step, V=-3.0, next_value=-3.0
        올바른 adv[T-1] = r + gamma*next_value - V = -0.5 + 0.99*(-3.0) - (-3.0) = -0.47
        이전 버그:  adv[T-1] = r + 0 - V             = -0.5 + 0      - (-3.0) = +2.5
        """
        T, r, V, nv = 5, -0.5, -3.0, -3.0
        rewards = np.full((T, 3), r, dtype=np.float32)
        values  = np.full(T, V,  dtype=np.float32)
        dones   = np.array([False] * (T - 1) + [True])

        adv, _ = mappo.compute_gae(rewards, values, nv, dones)

        expected = r + mappo.gamma * nv - V   # ≈ -0.47
        buggy    = r + 0.0 - V               # = +2.5

        # 올바른 값에 수렴해야 한다
        np.testing.assert_allclose(
            adv[-1], expected, atol=1e-5,
            err_msg=f"adv[T-1]={adv[-1, 0]:.4f}, expected≈{expected:.4f} "
                    f"(이전 버그 값={buggy:.1f})"
        )
        # 이전 버그 값과 달라야 한다 (회귀 방지)
        assert not np.allclose(adv[-1], buggy, atol=0.1), (
            f"이전 버그 값({buggy})이 여전히 반환됨 — truncation fix 미적용"
        )

    def test_non_terminal_steps_unaffected(self, mappo):
        """중간 step(done=False)의 advantage는 done 여부에 관계없이 동일하다."""
        T, r, V, nv = 5, -0.5, -3.0, -3.0
        rewards = np.full((T, 3), r, dtype=np.float32)
        values  = np.full(T, V,  dtype=np.float32)
        dones_t = np.array([False] * (T - 1) + [True])
        dones_f = np.array([False] * T)

        adv_t, _ = mappo.compute_gae(rewards, values, nv, dones_t)
        adv_f, _ = mappo.compute_gae(rewards, values, nv, dones_f)

        # 첫 번째 step은 두 경우 모두 동일해야 한다
        np.testing.assert_allclose(adv_t[0], adv_f[0], atol=1e-5)

    def test_gae_advantage_shape(self, mappo):
        """compute_gae 출력 shape이 [T, N]이어야 한다."""
        T, N = 10, 3
        rewards = np.zeros((T, N), dtype=np.float32)
        values  = np.zeros(T, dtype=np.float32)
        dones   = np.array([False] * (T - 1) + [True])

        adv, ret = mappo.compute_gae(rewards, values, 0.0, dones)

        assert adv.shape == (T, N), f"advantages shape {adv.shape} ≠ ({T}, {N})"
        assert ret.shape == (T, N), f"returns shape {ret.shape} ≠ ({T}, {N})"

    def test_returns_equal_advantages_plus_values(self, mappo):
        """returns = advantages + values (GAE 정의)."""
        T, N = 5, 3
        rewards = np.full((T, N), -0.3, dtype=np.float32)
        values  = np.full(T, -2.0, dtype=np.float32)
        dones   = np.array([False] * (T - 1) + [True])

        adv, ret = mappo.compute_gae(rewards, values, -2.0, dones)

        expected_ret = adv + values[:, None]
        np.testing.assert_allclose(ret, expected_ret, atol=1e-6)
