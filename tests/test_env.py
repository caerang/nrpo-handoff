"""
VFormationEnv 테스트

Fix 1 (이슈 9): lambda_forward=0.0일 때 전진 보상 성분이 완전히 제거되는지 검증.
  - 이전 버그: train_mappo.py가 항상 lambda_forward=0.1로 환경을 생성 → 모든 에이전트가
    +x 경계로 달려 15~35 스텝 내 벽 충돌 → formation error 단조 증가.
  - 수정: --lambda_forward CLI 인수 추가, Sanity check 기본값 0.0.
"""

import numpy as np
import pytest

from src.envs import VFormationEnv


class TestLambdaForwardFix:
    """Fix 1 — lambda_forward=0.0 회귀 테스트."""

    def _make_env(self, lambda_forward: float, seed: int = 42) -> VFormationEnv:
        return VFormationEnv(n_agents=3, max_steps=10, seed=seed,
                             lambda_forward=lambda_forward)

    def test_lambda_stored_correctly(self):
        """환경 생성 시 lambda_forward 값이 정확히 저장된다."""
        assert self._make_env(0.0).lambda_forward == 0.0
        assert self._make_env(0.1).lambda_forward == 0.1

    def test_forward_reward_is_zero_when_lambda_zero(self):
        """lambda_forward=0.0이면 vx>0이어도 전진 보상 기여가 0이다.

        검증 방법: 동일 상태에서 lambda_forward=0.0 vs 0.1 비교.
        차이 = lambda_forward * vx = 0.1 * vx.
        lambda_forward=0.0이면 차이가 0이어야 한다.
        """
        env0 = self._make_env(lambda_forward=0.0)
        env1 = self._make_env(lambda_forward=0.1)

        env0.reset()
        # 모든 에이전트에 +x 속도 1.0 m/s 강제 설정
        env0.velocities[:] = np.array([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]], dtype=np.float32)

        # 동일 상태를 env1에 복사
        env1.positions = env0.positions.copy()
        env1.velocities = env0.velocities.copy()

        r0 = env0._compute_rewards()
        r1 = env1._compute_rewards()

        for i in range(3):
            diff = r1[i] - r0[i]
            # lambda_forward=0.1, vx=1.0 → 차이 = 0.1 * 1.0 = 0.1
            assert abs(diff - 0.1) < 1e-6, (
                f"agent {i}: reward 차이 {diff:.6f} ≠ 0.1 "
                "(lambda_forward 파라미터가 reward에 반영되지 않음)"
            )

    def test_forward_reward_scales_with_velocity(self):
        """전진 보상은 lambda_forward * vx에 정확히 비례한다."""
        env = self._make_env(lambda_forward=0.2)
        env.reset()

        vx_values = [0.0, 0.5, 1.0, -0.5]
        for vx in vx_values:
            env.velocities[:] = np.array([[vx, 0.0]] * 3, dtype=np.float32)

            env_base = self._make_env(lambda_forward=0.0)
            env_base.positions = env.positions.copy()
            env_base.velocities = env.velocities.copy()

            r = env._compute_rewards()
            r_base = env_base._compute_rewards()

            for i in range(3):
                expected_fwd = 0.2 * vx
                actual_diff = r[i] - r_base[i]
                assert abs(actual_diff - expected_fwd) < 1e-6, (
                    f"vx={vx}, agent {i}: 전진 보상 차이 {actual_diff:.6f} ≠ {expected_fwd:.6f}"
                )

    def test_leader_formation_error_always_zero(self):
        """리더(i=0)의 formation error는 항상 0 (offset=(0,0)이므로 의도된 동작)."""
        env = self._make_env(lambda_forward=0.0)
        env.reset()
        errors = env._formation_errors()
        assert errors[0] == pytest.approx(0.0, abs=1e-6), (
            f"리더의 formation error={errors[0]:.6f} ≠ 0"
        )
