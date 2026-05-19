"""
G개 VFormationEnv를 순차적으로 rollout해 M²GRPO 학습용 버퍼를 반환한다.

병렬 처리가 아닌 순차 rollout: N=3, T=100, G=10이면 3000 step으로 충분히 빠르다.
"""

from __future__ import annotations

import numpy as np
import torch

from src.algorithms.mappo import SharedActor
from src.algorithms.m2grpo import compute_episode_returns
from src.envs.v_formation_env import VFormationEnv
from src.utils.running_stats import RunningMeanStd


@torch.no_grad()
def collect_parallel_rollouts(
    actor: SharedActor,
    envs: list[VFormationEnv],
    obs_rms: RunningMeanStd | None,
    device: torch.device,
    reward_scale: float = 1.0,
    gamma: float = 0.99,
) -> dict:
    """
    G개 환경에서 각 1 episode를 rollout하고 M²GRPO 버퍼를 반환한다.

    returns:
        returns          [G, N]           discounted episodic return (reward_scale 적용 후)
        obs              [G, T, N, D]     정규화된 관측 (학습용)
        raw_obs          [G, T, N, D]     원본 관측 (obs_rms.update()용)
        actions          [G, T, N, A]     raw (un-clamped)
        log_probs        [G, T, N]        old log_prob
        formation_errors list[float]      환경별 mean formation error
    """
    G = len(envs)
    N = envs[0].n_agents
    T = envs[0].max_steps
    D = envs[0].obs_dim
    A = envs[0].act_dim

    all_obs       = np.zeros((G, T, N, D), dtype=np.float32)
    all_raw_obs   = np.zeros((G, T, N, D), dtype=np.float32)
    all_actions   = np.zeros((G, T, N, A), dtype=np.float32)
    all_log_probs = np.zeros((G, T, N),    dtype=np.float32)
    all_rewards   = np.zeros((G, T, N),    dtype=np.float32)
    formation_errors = []

    def _normalize(obs_dict):
        if obs_rms is None:
            return obs_dict
        return {i: obs_rms.normalize(obs_dict[i]) for i in obs_dict}

    for j, env in enumerate(envs):
        obs = env.reset()
        ep_fe = []

        for t in range(T):
            obs_norm = _normalize(obs)

            # actor 입력: [N, D] 배치
            obs_arr = np.stack([obs_norm[i] for i in range(N)])      # [N, D]
            obs_t   = torch.FloatTensor(obs_arr).to(device)

            actions_arr  = np.zeros((N, A), dtype=np.float32)
            log_probs_arr = np.zeros(N, dtype=np.float32)
            for i in range(N):
                obs_i = obs_t[i].unsqueeze(0)                         # [1, D]
                a, lp = actor.sample(obs_i)
                actions_arr[i]   = a.squeeze(0).cpu().numpy()
                log_probs_arr[i] = lp.item()

            actions_dict = {i: actions_arr[i] for i in range(N)}
            next_obs, rewards, dones, infos = env.step(actions_dict)

            raw_obs_arr = np.stack([obs[i] for i in range(N)])        # [N, D]
            all_raw_obs[j, t]   = raw_obs_arr
            all_obs[j, t]       = np.stack([obs_norm[i] for i in range(N)])
            all_actions[j, t]   = actions_arr
            all_log_probs[j, t] = log_probs_arr
            all_rewards[j, t]   = np.array([rewards[i] for i in range(N)]) * reward_scale

            ep_fe.append(
                float(np.mean([infos[i]["formation_error"] for i in range(N)]))
            )
            obs = next_obs
            if all(dones.values()):
                break

        formation_errors.append(float(np.mean(ep_fe)))

    # 에피소드 return 계산: all_rewards[j] shape [T, N]
    returns = np.stack([
        compute_episode_returns(all_rewards[j], gamma=gamma)
        for j in range(G)
    ])  # [G, N]

    return {
        "returns":          returns,       # [G, N]     discounted — M²GRPO용
        "rewards":          all_rewards,   # [G, T, N]  step-level — NRPO용
        "obs":              all_obs,
        "raw_obs":          all_raw_obs,
        "actions":          all_actions,
        "log_probs":        all_log_probs,
        "formation_errors": formation_errors,
    }
