"""
MAPPO 알고리즘 테스트

Fix 2 (이슈 10): GAE truncation bootstrap 버그 검증.
Fix 3 (이슈 11): entropy_coeff 과다 + log_std 초기값 과대로 인한 수렴 정체 검증.
  - 이전 버그: entropy_coeff=0.05, initial log_std=0.0(σ=1.0)
    → 500 ep 후 σ: 1.00 → 0.91 (거의 불변) → 방향 학습 신호 약화 → plateau
  - 수정: entropy_coeff=0.005, initial log_std=-0.5(σ≈0.61)
    → 정책이 더 빠르게 결정론적으로 수렴
Fix 4 (이슈 12): sample() clamp 후 log_prob 계산 → importance ratio 편향.
  - 이전 버그: action = dist.sample().clamp(-1,1); log_prob = dist.log_prob(clamped)
    → σ=0.61일 때 ~10% action이 boundary에 걸려 잘못된 log_prob 사용
  - 수정: sample()은 raw action 반환, log_prob = dist.log_prob(raw), env가 clipping 처리
Fix 5 (이슈 13): 크리틱 학습 부족 → ep50 loss=0.056 → ep100 loss=0.674 발산.
  - 이전 버그: 엑터·크리틱 동일 옵티마이저·동일 epochs → 크리틱이 비정상 타깃 추적 실패
  - 수정: 크리틱 전용 옵티마이저(lr×3) + n_critic_epochs(default 10) 분리
Fix 6 (이슈 14): entropy_coeff=0.005 → log_std 단조 증가 → σ: 0.61→0.67 → formation 파괴.
  - 이전 버그: d(log_std)/d(epoch) = lr × entropy_coeff > 0 (항상 양수)
    → PPO 신호보다 entropy 항이 지배 → 정책이 더 random해짐 → formation error 증가
  - 수정: entropy_coeff=0.0 → PPO gradient만으로 log_std 조절 (formation task는 정밀 제어 필요)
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


class TestLogProbRawActionFix:
    """Fix 4 — sample() clamp 후 log_prob 편향 회귀 테스트."""

    def test_sample_returns_raw_unclamped_action(self):
        """sample()은 raw (클램핑 전) action을 반환해야 한다.

        이전 버그: action = dist.sample().clamp(-1, 1)
          → 모든 반환 action이 [-1, 1] 범위 → boundary 너머 raw action 정보 소실
          → evaluate()에서 잘못된 importance ratio 계산

        수정: sample()은 raw action을 반환하고 env.step()이 clipping 처리.
        """
        import copy
        from src.algorithms.mappo import SharedActor

        actor = SharedActor(obs_dim=2, act_dim=1)
        with torch.no_grad():
            actor.log_std.fill_(1.5)  # σ ≈ 4.5: 많은 action이 ±1 초과

        obs = torch.zeros(500, 2)
        actions, _ = actor.sample(obs)

        # 수정 후: raw action이므로 |action| > 1.0인 sample이 존재해야 함
        # 이전 버그: 모두 clamp되어 |action| ≤ 1.0
        assert (actions.abs() > 1.0).any(), (
            f"σ=4.5인데 |action| > 1.0인 sample 없음 — sample()이 clamp 중"
        )

    def test_sample_log_prob_consistent_with_raw_action(self):
        """sample()의 log_prob은 반환된 action과 일치해야 한다.

        sample() → (action, log_prob) → evaluate(obs, action)의 log_prob과 일치.
        이것이 PPO importance ratio의 기준이 된다.
        """
        from src.algorithms.mappo import SharedActor

        torch.manual_seed(0)
        actor = SharedActor(obs_dim=2, act_dim=1)
        obs = torch.zeros(50, 2)

        actions, log_probs_sample = actor.sample(obs)
        log_probs_eval, _ = actor.evaluate(obs, actions)

        torch.testing.assert_close(
            log_probs_sample, log_probs_eval, atol=1e-5, rtol=0,
            msg="sample()과 evaluate()의 log_prob이 불일치 — importance ratio 편향 발생"
        )

    def test_boundary_actions_have_distinct_log_probs(self):
        """raw action이 다르면 log_prob도 달라야 한다 (같은 값으로 clamp돼도).

        이전 버그: 여러 raw action(1.2, 1.8, 2.5)이 모두 1.0으로 clamp →
          log_prob(1.0)으로 동일해져 gradient 방향이 왜곡됨.
        수정: raw action의 log_prob을 사용하므로 값이 다양함.
        """
        from src.algorithms.mappo import SharedActor

        actor = SharedActor(obs_dim=2, act_dim=1)
        # 분포 mean을 크게 설정해 boundary 초과 action 강제 생성
        with torch.no_grad():
            actor.log_std.fill_(1.5)  # σ ≈ 4.5

        torch.manual_seed(42)
        obs = torch.zeros(1000, 2)
        actions, log_probs = actor.sample(obs)

        # |action| > 1.0인 sample들 (수정 후 존재)
        boundary_mask = (actions.abs() > 1.0).squeeze(-1)
        assert boundary_mask.sum() >= 2, "테스트 조건 불충분: boundary action이 2개 미만"

        # 이 sample들의 log_prob은 서로 달라야 함 (raw action이 각각 다르므로)
        boundary_lps = log_probs[boundary_mask]
        lp_std = boundary_lps.std().item()
        assert lp_std > 0.01, (
            f"boundary actions의 log_prob std={lp_std:.5f} — "
            f"모두 같은 값: clamp된 action의 log_prob을 쓰고 있음 (Fix 4 미적용)"
        )


class TestCriticSeparateOptimizerFix:
    """Fix 5 — 크리틱 전용 옵티마이저 + n_critic_epochs 회귀 테스트."""

    def test_mappo_has_n_critic_epochs(self):
        """MAPPO가 n_critic_epochs 파라미터를 수용해야 한다."""
        mappo = MAPPO(obs_dim=14, act_dim=2, n_agents=3, n_critic_epochs=10, device="cpu")
        assert hasattr(mappo, "n_critic_epochs"), "MAPPO에 n_critic_epochs 속성 없음"
        assert mappo.n_critic_epochs == 10

    def test_mappo_has_separate_critic_optimizer(self):
        """MAPPO가 크리틱 전용 옵티마이저를 가져야 한다.

        동일 옵티마이저 공유 시 크리틱에 충분한 lr/update 부여 불가.
        크리틱이 비정상 타깃을 추적하려면 높은 lr이 필요하다.
        """
        mappo = MAPPO(obs_dim=14, act_dim=2, n_agents=3, device="cpu")
        assert hasattr(mappo, "critic_optimizer"), (
            "MAPPO에 critic_optimizer 없음 — 크리틱 전용 옵티마이저 분리 필요"
        )
        assert hasattr(mappo, "actor_optimizer"), (
            "MAPPO에 actor_optimizer 없음 — 엑터 전용 옵티마이저 분리 필요"
        )

    def test_critic_converges_faster_with_more_epochs(self):
        """n_critic_epochs=20이 n_critic_epochs=2보다 같은 데이터에서 critic_loss를 낮춰야 한다."""
        import copy

        T, N, D = 50, 3, 4
        np.random.seed(1)
        buffer = {
            "obs":        np.random.randn(T, N, D).astype(np.float32) * 0.1,
            "actions":    np.random.randn(T, N, 2).astype(np.float32) * 0.1,
            "log_probs":  np.full((T, N), -1.0, dtype=np.float32),
            "advantages": np.random.randn(T, N).astype(np.float32) * 0.1,
            "returns":    np.ones((T, N), dtype=np.float32),  # 크리틱 타깃 = 1.0
        }

        torch.manual_seed(0)
        mappo_more = MAPPO(obs_dim=D, act_dim=2, n_agents=N, n_epochs=2,
                           n_critic_epochs=20, device="cpu")
        torch.manual_seed(0)
        mappo_std = MAPPO(obs_dim=D, act_dim=2, n_agents=N, n_epochs=2,
                          n_critic_epochs=2, device="cpu")

        losses_more = mappo_more.update(buffer)
        losses_std  = mappo_std.update(buffer)

        assert losses_more["critic_loss"] < losses_std["critic_loss"], (
            f"n_critic_epochs=20 critic_loss={losses_more['critic_loss']:.4f}이 "
            f"n_critic_epochs=2 critic_loss={losses_std['critic_loss']:.4f}보다 "
            f"낮지 않음 — 크리틱 epoch 분리 미적용"
        )


class TestEntropyCoeffZeroFix:
    """Fix 6 — entropy_coeff>0으로 log_std 단조 증가 → formation 학습 방해 회귀 테스트."""

    def test_default_entropy_coeff_is_zero(self):
        """MAPPO 기본 entropy_coeff는 0.0이어야 한다.

        entropy_coeff=0.005이면 d(log_std)/d(epoch) = lr × entropy_coeff > 0 (항상 양수):
          → 500 ep 학습 시 σ: 0.61 → 0.67 (단조 증가)
          → 정책이 더 random해져 formation error 증가 (ep50: 0.9m → ep250: 3.0m)
        """
        mappo = MAPPO(obs_dim=14, act_dim=2, n_agents=3, device="cpu")
        assert mappo.entropy_coeff == 0.0, (
            f"entropy_coeff={mappo.entropy_coeff}, expected 0.0 "
            f"(이전 버그: 0.005 → log_std 단조 증가로 formation 파괴)"
        )

    def test_positive_entropy_coeff_increases_log_std(self):
        """entropy_coeff>0이면 advantage=0인 환경에서도 log_std가 증가한다 (버그 재현).

        advantage=0 → PPO gradient=0 → entropy 항만 남아 log_std를 올림.
        이것이 이전 버그가 formation error를 증가시킨 원인.
        """
        T, N, D = 20, 2, 1
        np.random.seed(0)
        buffer = {
            "obs":        np.random.randn(T, N, D).astype(np.float32),
            "actions":    np.zeros((T, N, 1), dtype=np.float32),
            "log_probs":  np.full((T, N), -1.41, dtype=np.float32),
            "advantages": np.zeros((T, N), dtype=np.float32),  # PPO gradient = 0
            "returns":    np.zeros((T, N), dtype=np.float32),
        }

        # entropy_coeff=0.005, lr=0.1, n_epochs=100으로 증가를 관측 가능하게
        torch.manual_seed(0)
        mappo = MAPPO(obs_dim=D, act_dim=1, n_agents=N, n_epochs=100, n_critic_epochs=0,
                      entropy_coeff=0.005, lr=0.1, device="cpu")
        log_std_before = mappo.actor.log_std.detach().clone()

        mappo.update(buffer)

        log_std_after = mappo.actor.log_std.detach()
        assert (log_std_after > log_std_before + 0.01).all(), (
            f"entropy_coeff=0.005인데 log_std 증가 없음: "
            f"{log_std_before.item():.4f} → {log_std_after.item():.4f} — 이전 버그 재현 실패"
        )

    def test_zero_entropy_coeff_does_not_increase_log_std(self):
        """entropy_coeff=0.0이면 advantage=0인 환경에서 log_std가 증가하지 않는다.

        entropy 항이 없으면 PPO gradient(≈0)만 남아 log_std가 변하지 않아야 한다.
        """
        T, N, D = 20, 2, 1
        np.random.seed(0)
        buffer = {
            "obs":        np.random.randn(T, N, D).astype(np.float32),
            "actions":    np.zeros((T, N, 1), dtype=np.float32),
            "log_probs":  np.full((T, N), -1.41, dtype=np.float32),
            "advantages": np.zeros((T, N), dtype=np.float32),
            "returns":    np.zeros((T, N), dtype=np.float32),
        }

        torch.manual_seed(0)
        mappo = MAPPO(obs_dim=D, act_dim=1, n_agents=N, n_epochs=100, n_critic_epochs=0,
                      entropy_coeff=0.0, lr=0.1, device="cpu")
        log_std_before = mappo.actor.log_std.detach().clone()

        mappo.update(buffer)

        log_std_after = mappo.actor.log_std.detach()
        assert (log_std_after <= log_std_before + 0.01).all(), (
            f"entropy_coeff=0인데 log_std 증가: "
            f"{log_std_before.item():.4f} → {log_std_after.item():.4f}"
        )
