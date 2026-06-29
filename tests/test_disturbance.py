"""
외란 regime TDD — VFormationEnv에 공간-공통(common-mode) 보상 외란 추가.

목적: 이웃-상대 credit이 이론적으로 유리한 regime(common mode가 *제어 불가 외란*) 구성.
  reward_i += c_t  (c_t = 모든 에이전트에 공통, env별·step별 변동, 제어 불가)
  → neighbor-relative: 이웃 평균 빼기로 c_t 상쇄(robust). self-baseline(G축): c_t가 env마다 달라 swamp.

설계 불변식(이 테스트가 강제):
  1. lambda_disturbance>0가 *dynamics/formation_error를 바꾸지 않음*(보상 채널 한정) — 별도 dist_rng.
  2. 외란은 한 step에서 *모든 에이전트에 동일*(common mode).
  3. 외란은 step에 따라 변동(상수 아님).

red 먼저: lambda_disturbance 인자 없음 → TypeError.
"""
import numpy as np
import pytest

from src.envs import VFormationEnv


def _rollout(env, actions_seq):
    env.reset(seed=42)
    rew, fe = [], []
    for a in actions_seq:
        _, r, _, info = env.step(a)
        rew.append([r[i] for i in range(env.n_agents)])
        fe.append([info[i]["formation_error"] for i in range(env.n_agents)])
    return np.array(rew), np.array(fe)


def _actions(n_agents, steps, seed=0):
    rng = np.random.default_rng(seed)
    return [{i: rng.uniform(-1, 1, size=2).astype(np.float32) for i in range(n_agents)}
            for _ in range(steps)]


def test_disturbance_zero_is_baseline():
    """lambda_disturbance=0 → 외란 없는 기존 동작과 동일."""
    acts = _actions(4, 20)
    r0, _ = _rollout(VFormationEnv(n_agents=4, lambda_disturbance=0.0), acts)
    rb, _ = _rollout(VFormationEnv(n_agents=4), acts)  # 기본값
    assert np.allclose(r0, rb), "lambda_disturbance=0이 기본 동작과 다름"


def test_disturbance_does_not_change_dynamics():
    """외란은 보상 채널만 — formation_error(동역학)는 lambda와 무관해야."""
    acts = _actions(4, 20)
    _, fe0 = _rollout(VFormationEnv(n_agents=4, lambda_disturbance=0.0), acts)
    _, fed = _rollout(VFormationEnv(n_agents=4, lambda_disturbance=3.0), acts)
    assert np.allclose(fe0, fed), "외란이 formation_error(동역학)를 바꿈 (dist_rng 분리 실패)"


def test_disturbance_is_common_across_agents():
    """외란 shock은 한 step에서 모든 에이전트에 동일(common mode)."""
    acts = _actions(4, 20)
    r0, _ = _rollout(VFormationEnv(n_agents=4, lambda_disturbance=0.0), acts)
    rd, _ = _rollout(VFormationEnv(n_agents=4, lambda_disturbance=3.0), acts)
    shock = rd - r0                       # [T, N]
    # 각 step에서 에이전트 간 동일 → shock[:, j] 모두 같음
    assert np.allclose(shock - shock[:, :1], 0.0, atol=1e-5), "외란이 에이전트마다 다름 (common 아님)"


def test_disturbance_varies_over_time_and_nonzero():
    acts = _actions(4, 30)
    r0, _ = _rollout(VFormationEnv(n_agents=4, lambda_disturbance=0.0), acts)
    rd, _ = _rollout(VFormationEnv(n_agents=4, lambda_disturbance=3.0), acts)
    shock = (rd - r0)[:, 0]               # [T] (공통이므로 agent0 대표)
    assert np.abs(shock).mean() > 1e-3, "외란이 0 (적용 안 됨)"
    assert shock.std() > 1e-3, "외란이 step에 따라 변동 안 함(상수)"
