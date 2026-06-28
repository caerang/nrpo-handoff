"""
A1(α-shift) + C1(Δ-개선 비교) TDD — `docs/a1c1-cheaptest-plan.md` §E.

compute_nrpo_advantages 를 두 직교 축으로 일반화:
  - alpha       : neighbor-mean 계수. 1.0=기존(common 제거), <1=부분 복원. 공통 계수 (1−α).
  - signal_mode : 'level'=r (기존) | 'improvement'=Δr (시간차, backwards-credit 완화).

red 먼저: 구현 전엔 alpha/signal_mode 인자가 없어 TypeError → FAIL 확인.

검증 환경: 분자(residual)를 직접 읽으려고 sigma_mode='fixed', sigma_scale=1.0, adv_clip=0.0
(denom≈1, 클립 비활성) → advantages ≈ residual 그대로.
"""

import numpy as np
import pytest

from src.algorithms.nrpo import compute_nrpo_advantages, make_neighbor_graph


def _adv(rewards, graph, **kw):
    """분자 직접 읽기용 헬퍼: denom=1, clip off."""
    base = dict(sigma_mode="fixed", sigma_scale=1.0, adv_clip=0.0)
    base.update(kw)
    return compute_nrpo_advantages(rewards, graph, **base)


# ── 1. 하위호환: 기본값 == (alpha=1.0, signal='level') ──────────────────────────
def test_backward_compat_defaults_equal_alpha1_level():
    rng = np.random.default_rng(0)
    r = rng.standard_normal((2, 5, 3)).astype(np.float32)
    g = make_neighbor_graph(3, "full")

    a_default = _adv(r, g)
    a_explicit = _adv(r, g, alpha=1.0, signal_mode="level")
    assert np.array_equal(a_default, a_explicit), "기본값이 alpha=1.0/level과 달라짐 (하위호환 깨짐)"


# ── 2. common-mode 복원 불변식 (핵심) ───────────────────────────────────────────
def test_common_mode_restoration_invariant():
    """모든 보상에 +c → α=1은 advantage 불변(common 블라인드),
       α<1은 c·(1−α) 만큼 균일 이동(common 복원)."""
    rng = np.random.default_rng(1)
    r = rng.standard_normal((2, 4, 3)).astype(np.float32)
    g = make_neighbor_graph(3, "full")
    c = np.float32(3.7)

    # α=1.0 → +c에 불변
    a1 = _adv(r, g, alpha=1.0)
    a1c = _adv(r + c, g, alpha=1.0)
    assert np.allclose(a1, a1c, atol=1e-4), "α=1인데 +c에 반응함 (common이 살아있음)"

    # α=0.5 → +c가 c·(1−α)=0.5c 만큼 균일 이동
    a5 = _adv(r, g, alpha=0.5)
    a5c = _adv(r + c, g, alpha=0.5)
    shift = a5c - a5
    assert np.allclose(shift, float(c) * 0.5, atol=1e-3), \
        f"α=0.5인데 common 복원 이동량이 0.5c가 아님 (관측 평균 {shift.mean():.4f})"


# ── 3. α 선형성: A_{α=0} − A_{α=1} == 이웃 평균 ─────────────────────────────────
def test_alpha_linearity_equals_neighbor_mean():
    # G=1,T=1,N=3 full graph: 이웃평균 손계산
    r = np.array([[[1.0, 2.0, 4.0]]], dtype=np.float32)  # [G=1,T=1,N=3]
    g = make_neighbor_graph(3, "full")

    a0 = _adv(r, g, alpha=0.0)   # = 생보상 x_i
    a1 = _adv(r, g, alpha=1.0)   # = x_i − 이웃평균
    nbr_mean = np.array([[[ (2 + 4) / 2, (1 + 4) / 2, (1 + 2) / 2 ]]], dtype=np.float32)  # [3,2.5,1.5]

    assert np.allclose(a0, r, atol=1e-5), "α=0이 생보상과 다름"
    assert np.allclose(a0 - a1, nbr_mean, atol=1e-5), "A0−A1이 이웃평균과 다름 (α 선형성 깨짐)"


# ── 4. C1 Δ-개선: 시간상수→0, 개선 에이전트→+ ──────────────────────────────────
def test_improvement_zero_when_constant_in_time():
    rng = np.random.default_rng(2)
    base = rng.standard_normal((2, 1, 3)).astype(np.float32)
    r = np.repeat(base, 5, axis=1)  # 모든 t 동일 → Δ=0
    g = make_neighbor_graph(3, "full")

    a = _adv(r, g, alpha=1.0, signal_mode="improvement")
    assert np.allclose(a, 0.0, atol=1e-6), "시간상수 보상인데 Δ-advantage가 0이 아님"


def test_improvement_rewards_improving_agent():
    """t=1에 agent0만 개선(Δ>0), 이웃 정체(Δ=0) → agent0 +, 이웃 −."""
    r = np.zeros((1, 2, 3), dtype=np.float32)
    r[0, 1, 0] = 1.0  # agent0만 t=1에 보상 +1 (Δ=+1), 나머지 0
    g = make_neighbor_graph(3, "full")

    a = _adv(r, g, alpha=0.5, signal_mode="improvement")
    assert a[0, 1, 0] > 0, "개선한 agent0의 advantage가 +가 아님 (backwards-credit 미수정)"
    assert a[0, 1, 1] < 0, "정체한 이웃 agent1의 advantage가 −가 아님"


# ── 5. shape / NaN / t=0 경계 ──────────────────────────────────────────────────
def test_shape_nan_and_t0_boundary():
    rng = np.random.default_rng(3)
    r = rng.standard_normal((3, 6, 5)).astype(np.float32)
    g = make_neighbor_graph(5, "ring")

    a = _adv(r, g, alpha=0.75, signal_mode="improvement")
    assert a.shape == (3, 6, 5)
    assert not np.isnan(a).any()
    # t=0은 Δ=0 → residual 0 → advantage 0
    assert np.allclose(a[:, 0, :], 0.0, atol=1e-6), "improvement 모드 t=0 경계가 0이 아님"


def test_invalid_signal_mode_raises():
    r = np.zeros((1, 2, 3), dtype=np.float32)
    g = make_neighbor_graph(3, "full")
    with pytest.raises(ValueError):
        _adv(r, g, signal_mode="nope")
