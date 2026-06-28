"""
귀인 실험 2: self-baseline (M²GRPO식, 이웃 아님) step-level advantage TDD.

compute_self_advantages: 각 (t,i)에서 G개 병렬 env 축으로 z-score.
  x = r(level) | Δr(improvement) → A[g,t,i] = (x[g,t,i] − mean_g x[:,t,i]) / (std_g + ε)
→ 이웃 정보 0, "self(자기 다른-env 평균) baseline + step-level + (Δ)" 셀.
  neighbor+Δ(a*_imp) vs self+Δ 비교로 "이웃이 본질인가 Δ가 본질인가" 분리.

red 먼저: 구현 전엔 함수 없음 → ImportError/AttributeError.
"""
import numpy as np
import pytest

from src.algorithms import nrpo as nrpo_mod


def _self(rewards, **kw):
    base = dict(eps=1e-8, adv_clip=0.0)
    base.update(kw)
    return nrpo_mod.compute_self_advantages(rewards, **base)


def test_shape_and_no_nan():
    rng = np.random.default_rng(0)
    r = rng.standard_normal((4, 6, 3)).astype(np.float32)
    a = _self(r, signal_mode="level")
    assert a.shape == (4, 6, 3)
    assert not np.isnan(a).any()


def test_zero_mean_across_G():
    """self-baseline = G축 z-score → 각 (t,i) 열의 G축 평균 ≈ 0."""
    rng = np.random.default_rng(1)
    r = rng.standard_normal((8, 5, 3)).astype(np.float32)
    a = _self(r, signal_mode="level")
    assert np.allclose(a.mean(axis=0), 0.0, atol=1e-4), "G축 평균이 0이 아님 (self-baseline 아님)"


def test_improvement_constant_in_time_zero():
    rng = np.random.default_rng(2)
    base = rng.standard_normal((4, 1, 3)).astype(np.float32)
    r = np.repeat(base, 5, axis=1)  # 모든 t 동일 → Δ=0
    a = _self(r, signal_mode="improvement")
    assert np.allclose(a, 0.0, atol=1e-6), "시간상수인데 Δ self-advantage가 0이 아님"


def test_improvement_t0_boundary():
    rng = np.random.default_rng(3)
    r = rng.standard_normal((4, 6, 3)).astype(np.float32)
    a = _self(r, signal_mode="improvement")
    assert np.allclose(a[:, 0, :], 0.0, atol=1e-6), "improvement t=0 경계가 0이 아님"


def test_single_env_no_nan():
    """G=1 → std_g=0 → 0/eps=0, NaN 없어야."""
    r = np.ones((1, 4, 3), dtype=np.float32)
    a = _self(r, signal_mode="level")
    assert not np.isnan(a).any()
    assert np.allclose(a, 0.0, atol=1e-3)


def test_return_stats_has_keys():
    rng = np.random.default_rng(4)
    r = rng.standard_normal((4, 5, 3)).astype(np.float32)
    a, stats = _self(r, signal_mode="level", return_stats=True)
    for k in ("nbr_sigma", "adv_std", "resid_std", "scale_used"):
        assert k in stats, f"stats에 '{k}' 없음 (train 로깅 호환 깨짐)"


def test_invalid_signal_mode_raises():
    r = np.zeros((2, 3, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        _self(r, signal_mode="nope")


# ── self_level='episode' (통제 비교용: episode-level self-baseline) ──────────────
def test_episode_default_is_step_backcompat():
    """self_level 기본='step' → 기존 동작 불변 (per-(t,i) z-score)."""
    rng = np.random.default_rng(10)
    r = rng.standard_normal((6, 5, 3)).astype(np.float32)
    a_def = _self(r, signal_mode="level")
    a_step = _self(r, signal_mode="level", self_level="step")
    assert np.array_equal(a_def, a_step)


def test_episode_constant_over_time():
    """self_level='episode' → 한 에피소드 내 모든 t가 동일 advantage(broadcast)."""
    rng = np.random.default_rng(11)
    r = rng.standard_normal((6, 7, 3)).astype(np.float32)
    a = _self(r, signal_mode="level", self_level="episode")
    # 각 (g,i)에서 t축 분산 0
    assert np.allclose(a.std(axis=1), 0.0, atol=1e-5), "episode 모드인데 t에 따라 advantage가 변함"


def test_episode_zero_mean_across_G():
    rng = np.random.default_rng(12)
    r = rng.standard_normal((8, 5, 3)).astype(np.float32)
    a = _self(r, signal_mode="level", self_level="episode")
    assert np.allclose(a.mean(axis=0), 0.0, atol=1e-4), "episode self-baseline G축 평균이 0 아님"


def test_invalid_self_level_raises():
    r = np.zeros((2, 3, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        _self(r, self_level="nope")
