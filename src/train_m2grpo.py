"""
M²GRPO 학습 스크립트 — Phase 3.

실행 (단일 seed):
    docker compose run --rm swarm-grpo python src/train_m2grpo.py --seed 0

실행 (3 seeds 순차):
    docker compose run --rm swarm-grpo bash -c \\
      "for seed in 0 1 2; do python src/train_m2grpo.py --seed \\$seed; done"

통과 기준: 1000 episodes 내 formation error 50% 이상 감소 (deterministic eval 기준).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")

from src.envs import VFormationEnv
from src.algorithms.m2grpo import M2GRPO, compute_magrpo_advantages
from src.utils.parallel_envs import collect_parallel_rollouts
from src.utils.running_stats import RunningMeanStd


# ──────────────────────────────────────────────────────────────────────────────
# 평가 / 시각화 헬퍼
# ──────────────────────────────────────────────────────────────────────────────

def run_eval(
    env: VFormationEnv,
    agent: M2GRPO,
    n_eps: int = 5,
    obs_rms: RunningMeanStd | None = None,
) -> float:
    """결정론적 policy로 n_eps 에피소드 평가 → mean formation error."""
    saved_rng = env.rng
    errors = []
    for i in range(n_eps):
        obs = env.reset(seed=9000 + i)
        fe_steps = []
        for _ in range(env.max_steps):
            obs_in = {j: obs_rms.normalize(obs[j]) for j in obs} if obs_rms else obs
            actions = agent.get_deterministic_actions(obs_in)
            obs, _, dones, infos = env.step(actions)
            fe_steps.append(
                np.mean([infos[j]["formation_error"] for j in range(env.n_agents)])
            )
            if all(dones.values()):
                break
        errors.append(float(np.mean(fe_steps)))
    env.rng = saved_rng
    return float(np.mean(errors))


def visualize_trajectory(
    env: VFormationEnv,
    agent: M2GRPO,
    save_path: str,
    obs_rms: RunningMeanStd | None = None,
):
    """학습된 policy로 1 episode rollout 후 trajectory 저장."""
    saved_rng = env.rng
    obs = env.reset(seed=999)
    trajectory = [env.positions.copy()]
    fe_list = []

    for _ in range(env.max_steps):
        obs_in = {i: obs_rms.normalize(obs[i]) for i in obs} if obs_rms else obs
        actions = agent.get_deterministic_actions(obs_in)
        obs, _, dones, infos = env.step(actions)
        trajectory.append(env.positions.copy())
        fe_list.append(
            np.mean([infos[i]["formation_error"] for i in range(env.n_agents)])
        )
        if all(dones.values()):
            break

    env.render(show=False, save_path=save_path, trajectory=trajectory)
    env.rng = saved_rng
    return float(np.mean(fe_list))


def plot_learning_curves(
    ep_returns: list,
    ep_errors: list,
    seed: int,
    save_path: str,
    window: int = 25,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"M²GRPO — seed={seed}", fontsize=12)

    for ax, (data, title, ylabel, color) in zip(axes, [
        (ep_returns, "Episode Return",           "Return",   "steelblue"),
        (ep_errors,  "Mean Formation Error (m)", "Error (m)", "coral"),
    ]):
        ax.plot(data, alpha=0.3, color=color, linewidth=0.7)
        if len(data) >= window:
            s = np.convolve(data, np.ones(window) / window, mode="valid")
            ax.plot(range(window - 1, len(data)), s,
                    color=color, linewidth=2, label="smoothed")
        else:
            ax.plot(data, color=color, linewidth=2, label="raw")
        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
# 학습 루프
# ──────────────────────────────────────────────────────────────────────────────

def train(args) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    run_id   = args.run_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir  = os.path.join(args.save_dir, run_id)
    save_dir = os.path.join(run_dir, f"seed_{args.seed}")
    ckpt_dir = os.path.join(save_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    writer = SummaryWriter(os.path.join(save_dir, "logs"))

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(f"\n{'='*60}")
    print(f"M²GRPO Training | seed={args.seed} | device={device_str} | N={args.n_agents}")
    print(f"episodes={args.n_episodes} | G={args.G} | save → {save_dir}")
    print(f"{'='*60}")

    # G개 병렬 환경: 각자 독립 seed
    envs = [
        VFormationEnv(n_agents=args.n_agents, max_steps=100, seed=args.seed * 100 + j,
                      lambda_forward=args.lambda_forward, lambda_disturbance=args.lambda_disturbance,
                      formation=args.formation, graph_type=args.graph_type, k_obs=args.k_obs)
        for j in range(args.G)
    ]
    eval_env = VFormationEnv(n_agents=args.n_agents, max_steps=100, seed=args.seed,
                             formation=args.formation, graph_type=args.graph_type, k_obs=args.k_obs)

    agent = M2GRPO(
        obs_dim=envs[0].obs_dim,
        act_dim=envs[0].act_dim,
        n_agents=envs[0].n_agents,
        G=args.G,
        gamma=0.99,
        clip_eps=0.2,
        lr=1e-3,
        n_epochs=args.n_epochs,
        max_grad_norm=0.5,
        entropy_coeff=args.entropy_coeff,
        device=device_str,
    )

    obs_rms = RunningMeanStd(shape=(envs[0].obs_dim,))

    ep_returns: list[float] = []
    ep_errors:  list[float] = []
    eval_log:   list[tuple[int, float]] = []
    start_time = time.time()

    # 초기 deterministic eval
    init_eval_fe = run_eval(eval_env, agent, n_eps=5, obs_rms=obs_rms)
    eval_log.append((0, init_eval_fe))
    writer.add_scalar("eval/formation_error", init_eval_fe, 0)
    print(f"[초기 eval] deterministic policy formation error: {init_eval_fe:.3f} m")

    header = (
        f"{'Episode':>8} {'Return':>10} {'FormErr':>10} "
        f"{'EvalErr':>9} {'ActorL':>9} {'Entropy':>9}"
    )
    print(header)
    print("-" * 60)

    for ep in range(1, args.n_episodes + 1):
        # 1. G개 환경 병렬 rollout
        buf = collect_parallel_rollouts(
            actor=agent.actor,
            envs=envs,
            obs_rms=obs_rms,
            device=device,
            reward_scale=args.reward_scale,
            gamma=0.99,
        )

        # obs_rms 업데이트
        obs_rms.update(buf["raw_obs"].reshape(-1, envs[0].obs_dim))

        # 2. MAGRPO advantage 계산 (axis=0 열 방향)
        advantages = compute_magrpo_advantages(buf["returns"])  # [G, N]

        # 3. PPO-clip update
        losses = agent.update({
            "obs":        buf["obs"],
            "actions":    buf["actions"],
            "log_probs":  buf["log_probs"],
            "advantages": advantages,
        })

        # 로깅 (원본 스케일 return)
        mean_ret = float(buf["returns"].mean())
        mean_fe  = float(np.mean(buf["formation_errors"]))
        ep_returns.append(mean_ret)
        ep_errors.append(mean_fe)

        writer.add_scalar("train/episode_return", mean_ret, ep)
        writer.add_scalar("train/formation_error", mean_fe, ep)
        writer.add_scalar("train/actor_loss",  losses["actor_loss"], ep)
        writer.add_scalar("train/entropy",     losses["entropy"],    ep)

        eval_fe_str = "     -"
        if ep % args.eval_interval == 0:
            eval_fe = run_eval(eval_env, agent, n_eps=5, obs_rms=obs_rms)
            eval_log.append((ep, eval_fe))
            writer.add_scalar("eval/formation_error", eval_fe, ep)
            eval_fe_str = f"{eval_fe:>6.3f}"

        if ep % args.log_interval == 0:
            n = args.log_interval
            elapsed = time.time() - start_time
            print(
                f"{ep:>8d} "
                f"{np.mean(ep_returns[-n:]):>10.3f} "
                f"{np.mean(ep_errors[-n:]):>10.3f} "
                f"{eval_fe_str:>9} "
                f"{losses['actor_loss']:>9.4f} "
                f"{losses['entropy']:>9.4f}  "
                f"[{elapsed:.0f}s]"
            )

    # 저장
    agent.save(os.path.join(ckpt_dir, "final.pt"))

    plot_learning_curves(
        ep_returns, ep_errors, args.seed,
        save_path=os.path.join(save_dir, "learning_curve.png"),
    )

    traj_fe = visualize_trajectory(
        eval_env, agent,
        save_path=os.path.join(save_dir, "trajectory.png"),
        obs_rms=obs_rms,
    )

    # Sanity check
    init_fe_eval  = eval_log[0][1]
    final_fe_eval = eval_log[-1][1]
    reduction_eval = (init_fe_eval - final_fe_eval) / (init_fe_eval + 1e-8) * 100.0

    writer.close()

    print(f"\n{'─'*60}")
    print(f"Saved: {save_dir}/learning_curve.png | trajectory.png")
    print(f"\n=== Phase 3 Sanity Check (deterministic eval 기준) ===")
    print(f"  초기 eval (random policy):  {init_fe_eval:.3f} m  [ep=0]")
    print(f"  최종 eval (학습 후):         {final_fe_eval:.3f} m  [ep={eval_log[-1][0]}]")
    print(f"  Reduction: {reduction_eval:.1f}%")
    print(f"  Trajectory mean error: {traj_fe:.3f} m")
    passed = reduction_eval > 50.0
    print(f"  결과 (>50% 감소): {'✅ PASS' if passed else '❌ FAIL — 파라미터 재검토 필요'}")

    result = {
        "seed":          args.seed,
        "init_fe_eval":  init_fe_eval,
        "final_fe_eval": final_fe_eval,
        "reduction_pct": reduction_eval,
        "passed":        passed,
    }

    from src.utils.experiment_log import write_experiment_log
    write_experiment_log(run_dir, algo_name="M2GRPO", args=args, result=result)

    return result


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="M²GRPO training for V-formation")
    parser.add_argument("--seed",          type=int,   default=0)
    parser.add_argument("--n_agents",      type=int,   default=3,
                        help="에이전트 수 (기본 3)")
    parser.add_argument("--n_episodes",    type=int,   default=1000)
    parser.add_argument("--G",             type=int,   default=10,
                        help="병렬 환경 수 (기본 10)")
    parser.add_argument("--n_epochs",      type=int,   default=4,
                        help="PPO inner epoch 수 (기본 4)")
    parser.add_argument("--log_interval",  type=int,   default=50)
    parser.add_argument("--eval_interval", type=int,   default=50)
    parser.add_argument("--reward_scale",  type=float, default=0.1)
    parser.add_argument("--lambda_forward", type=float, default=0.0)
    parser.add_argument("--lambda_disturbance", type=float, default=0.0,
                        help="공간-공통(common-mode) 보상 외란 강도(학습 env만). >0이면 differential-mode regime")
    parser.add_argument("--entropy_coeff",  type=float, default=0.0)
    parser.add_argument("--formation",   type=str, default="v",
                        help="대형: 'v'(기존 소규모) | 'grid'(확장형 large-N trend-test)")
    parser.add_argument("--graph_type",  type=str, default="full",
                        help="국소 관측 이웃 그래프: 'full'|'ring'|'grid' (k_obs와 함께)")
    parser.add_argument("--k_obs",       type=int, default=None,
                        help="국소 관측 이웃 수. set이면 obs_dim=6+4k (N-무관). None=전체 이웃")
    parser.add_argument("--save_dir",  type=str, default="results/m2grpo")
    parser.add_argument("--run_id",   type=str, default=None,
                        help="실험 Run ID (기본: 자동 타임스탬프). 여러 seed를 같은 run으로 묶으려면 동일한 값을 지정한다.")
    parser.add_argument("--note",     type=str, default="",
                        help="실험 목적 메모 (experiment.md에 기록)")
    args = parser.parse_args()

    train(args)
