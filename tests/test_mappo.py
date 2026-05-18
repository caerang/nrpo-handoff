"""
MAPPO 알고리즘 테스트

Fix 2 (이슈 10): GAE truncation bootstrap 버그 검증.
Fix 3 (이슈 11): entropy_coeff 과다 + log_std 초기값 과대로 인한 수렴 정체 검증.
  - 이전 버그: entropy_coeff=0.05, initial log_std=0.0(σ=1.0)
    → 500 ep 후 σ: 1.00 → 0.91 (거의 불변) → 방향 학습 신호 약화 → plateau
  - 수정: entropy_coeff=0.005, initial log_std=-0.5(σ≈0.61)
    → 정책이 더 빠르게 결정론적으로 수렴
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


class TestEntropyConvergenceFix:
    """Fix 3 — entropy_coeff 과다 + log_std 초기값 과대로 인한 수렴 정체 회귀 테스트."""

    def test_initial_actor_std_is_reduced(self):
        """SharedActor 초기 std ≈ exp(-0.5) ≈ 0.607 (이전: exp(0.0) = 1.0).

        log_std=-0.5에서 시작해야 탐색 노이즈가 줄어 goal 방향 신호를 더 잘 학습할 수 있다.
        """
        from src.algorithms.mappo import SharedActor
        actor = SharedActor(obs_dim=14, act_dim=2)
        actual_std = actor.log_std.exp().mean().item()
        expected_std = np.exp(-0.5)  # ≈ 0.6065
        assert abs(actual_std - expected_std) < 1e-4, (
            f"initial std={actual_std:.4f}, expected≈{expected_std:.4f} "
            f"(이전 버그: std=1.0 — log_std 초기값 수정 필요)"
        )

    def test_entropy_coeff_is_reduced(self):
        """MAPPO 기본 entropy_coeff ≤ 0.01 (이전: 0.05).

        entropy_coeff=0.05는 정책이 결정론적으로 수렴하는 것을 억제해
        500 ep 후에도 σ: 1.0 → 0.91로 거의 변하지 않는 plateau를 유발했다.
        """
        mappo = MAPPO(obs_dim=14, act_dim=2, n_agents=3, device="cpu")
        assert mappo.entropy_coeff <= 0.01, (
            f"entropy_coeff={mappo.entropy_coeff}, expected ≤ 0.01 "
            f"(이전 버그: 0.05 — 수렴 억제)"
        )

    def test_initial_entropy_is_below_threshold(self):
        """초기 entropy가 log_std=-0.5 기준값(≈1.84)에 해당해야 한다.

        log_std=0.0(이전): H = 2*(0.5 + 0.5*ln(2πe) + 0.0) ≈ 2.84  ← 탐색 과다
        log_std=-0.5(수정): H = 2*(0.5 + 0.5*ln(2πe) - 0.5) ≈ 1.84  ← 방향 학습 용이
        """
        import torch
        from src.algorithms.mappo import SharedActor

        actor = SharedActor(obs_dim=14, act_dim=2)
        obs = torch.zeros(1, 14)
        entropy = actor._dist(obs).entropy().sum(-1).item()
        assert entropy < 2.0, (
            f"초기 entropy={entropy:.4f}, expected < 2.0 "
            f"(이전 버그: log_std=0.0 → entropy≈2.84)"
        )
