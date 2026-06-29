"""
Phase 0.3 통합 smoke 테스트 — 세 학습 스크립트가 large-N trend-test 플래그
(--formation grid --graph_type grid --k_obs K)를 VFormationEnv로 전달하는지 검증.

핵심 불변식:
  - 국소 관측(k_obs)이면 obs_dim = 6 + 4*k_obs → **N과 무관** (N=5도 N=50도 동일).
  - 세 스크립트(train_nrpo/m2grpo/mappo)가 새 플래그를 *실제로* env에 넘긴다.

각 train()을 N∈{5,50}, 2 episodes 초소형으로 돌려 끝까지 도는지(sanity)도 본다.
"""

import argparse
import importlib

import pytest

from src.envs import VFormationEnv


class _EnvRecorder:
    """VFormationEnv를 감싸 생성 kwargs와 인스턴스를 기록하는 레코더."""

    def __init__(self):
        self.kwargs: list[dict] = []
        self.envs: list[VFormationEnv] = []

    def factory(self):
        def make(*a, **kw):
            env = VFormationEnv(*a, **kw)
            self.kwargs.append(kw)
            self.envs.append(env)
            return env
        return make


def _base_args(n_agents: int, save_dir: str) -> dict:
    return dict(
        seed=0,
        n_agents=n_agents,
        n_episodes=2,
        G=2,
        n_epochs=2,
        log_interval=2,
        eval_interval=2,
        reward_scale=0.1,
        lambda_forward=0.0,
        lambda_disturbance=0.0,
        entropy_coeff=0.0,
        save_dir=save_dir,
        run_id="smoke",
        note="",
        # trend-test 플래그
        formation="grid",
        graph_type="grid",
        k_obs=4,
    )


def _nrpo_args(n_agents, save_dir):
    a = _base_args(n_agents, save_dir)
    a.update(dict(
        lr=3e-4, adv_clip=5.0, kl_coeff=0.0, kl_ref_update_interval=50,
        lr_decay=1.0, sigma_mode="global", sigma_ema_decay=0.99,
        alpha=1.0, signal_mode="level", baseline="neighbor", self_level="step",
    ))
    return argparse.Namespace(**a)


def _m2grpo_args(n_agents, save_dir):
    return argparse.Namespace(**_base_args(n_agents, save_dir))


def _mappo_args(n_agents, save_dir):
    a = _base_args(n_agents, save_dir)
    a.update(dict(n_critic_epochs=2))
    return argparse.Namespace(**a)


ALGOS = [
    ("src.train_nrpo", _nrpo_args),
    ("src.train_m2grpo", _m2grpo_args),
    ("src.train_mappo", _mappo_args),
]
EXPECTED_OBS_DIM = 6 + 4 * 4  # k_obs=4 → 22, N-무관


@pytest.mark.parametrize("module_name,args_fn", ALGOS,
                         ids=[m.split(".")[-1] for m, _ in ALGOS])
@pytest.mark.parametrize("n_agents", [5, 50])
def test_train_threads_trend_flags_to_env(module_name, args_fn, n_agents,
                                          tmp_path, monkeypatch):
    mod = importlib.import_module(module_name)
    rec = _EnvRecorder()
    monkeypatch.setattr(mod, "VFormationEnv", rec.factory())

    args = args_fn(n_agents, str(tmp_path / module_name.split(".")[-1]))
    result = mod.train(args)

    # 1) 끝까지 돌고 결과 dict 반환
    assert isinstance(result, dict) and "passed" in result

    # 2) 모든 env가 trend 플래그로 생성됨
    assert rec.kwargs, "VFormationEnv가 한 번도 생성되지 않음"
    for kw in rec.kwargs:
        assert kw.get("formation") == "grid"
        assert kw.get("graph_type") == "grid"
        assert kw.get("k_obs") == 4

    # 3) 국소 관측 → obs_dim이 N-무관 (=22)
    for env in rec.envs:
        assert env.obs_dim == EXPECTED_OBS_DIM, (
            f"N={n_agents}: obs_dim={env.obs_dim} (기대 {EXPECTED_OBS_DIM}, N-무관)"
        )
