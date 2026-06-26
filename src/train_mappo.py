"""
MAPPO 학습 스크립트 — Phase 2 sanity check.

실행 (단일 seed):
    docker compose run --rm swarm-grpo python src/train_mappo.py --seed 0

실행 (3 seeds 순차):
    for seed in 0 1 2; do
        docker compose run --rm swarm-grpo python src/train_mappo.py --seed $seed
    done

통과 기준: 500 episodes 내 formation error 50% 이상 감소.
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
from src.algorithms import MAPPO
from src.utils.running_stats import RunningMeanStd


# ──────────────────────────────────────────────────────────────────────────────
# Episode collection
# ──────────────────────────────────────────────────────────────────────────────

def collect_episode(
    env: VFormationEnv,
    mappo: MAPPO,
    obs_rms: RunningMeanStd | None = None,
    deterministic: bool = False,
):
    """
    한 episode를 rollout해 버퍼와 통계를 반환한다.

    returns:
        buffer          dict of numpy arrays
        next_value      float (bootstrap)
        formation_errors list[float], step별 mean formation error
    """
    obs = env.reset()

    raw_obs_buf, norm_obs_buf = [], []
    act_buf, lp_buf, rew_buf, val_buf, done_buf = [], [], [], [], []
    formation_errors = []

    def _norm(obs_dict):
        if obs_rms is None:
            return obs_dict
        return {i: obs_rms.normalize(obs_dict[i]) for i in obs_dict}

    for _ in range(env.max_steps):
        obs_norm = _norm(obs)
        if deterministic:
            actions  = mappo.get_deterministic_actions(obs_norm)
            log_probs = {i: 0.0 for i in range(env.n_agents)}
            value     = 0.0
        else:
            actions, log_probs, value = mappo.get_actions(obs_norm)

        next_obs, rewards, dones, infos = env.step(actions)

        raw_obs_buf.append(np.array([obs[i]      for i in range(env.n_agents)]))  # raw
        norm_obs_buf.append(np.array([obs_norm[i] for i in range(env.n_agents)])) # normalized
        act_buf.append(np.array([actions[i]   for i in range(env.n_agents)]))
        lp_buf.append(np.array([log_probs[i]  for i in range(env.n_agents)]))
        rew_buf.append(np.array([rewards[i]   for i in range(env.n_agents)]))
        val_buf.append(value)
        done_buf.append(any(dones.values()))
        formation_errors.append(
            float(np.mean([infos[i]["formation_error"] for i in range(env.n_agents)]))
        )

        obs = next_obs
        if all(dones.values()):
            break

    _, _, next_value = mappo.get_actions(_norm(obs))

    buffer = {
        "obs":       np.array(norm_obs_buf),  # [T, N, D] 정규화된 관측 (학습용)
        "raw_obs":   np.array(raw_obs_buf),   # [T, N, D] 원본 관측 (obs_rms 업데이트용)
        "actions":   np.array(act_buf),       # [T, N, A]
        "log_probs": np.array(lp_buf),        # [T, N]
        "rewards":   np.array(rew_buf),       # [T, N]
        "values":    np.array(val_buf),       # [T]
        "dones":     np.array(done_buf),      # [T]
    }
    return buffer, next_value, formation_errors


# ──────────────────────────────────────────────────────────────────────────────
# Visualization helpers
# ──────────────────────────────────────────────────────────────────────────────

def run_eval(
    env: VFormationEnv, mappo: MAPPO, n_eps: int = 5,
    obs_rms: RunningMeanStd | None = None,
) -> float:
    """결정론적 policy로 n_eps 에피소드 평가 → mean formation error.

    stochastic 학습 에피소드는 entropy에 오염되어 실제 policy 품질을 반영 못 함.
    이 함수는 mean action만 사용해 순수 policy 품질을 측정한다.
    training env의 rng 상태를 보존하기 위해 별도 rng를 사용한다.
    """
    saved_rng = env.rng
    errors = []
    for i in range(n_eps):
        obs = env.reset(seed=9000 + i)
        fe_steps = []
        for _ in range(env.max_steps):
            obs_in = {j: obs_rms.normalize(obs[j]) for j in obs} if obs_rms else obs
            actions = mappo.get_deterministic_actions(obs_in)
            obs, _, dones, infos = env.step(actions)
            fe_steps.append(np.mean([infos[j]["formation_error"] for j in range(env.n_agents)]))
            if all(dones.values()):
                break
        errors.append(float(np.mean(fe_steps)))
    env.rng = saved_rng  # training rng 복원
    return float(np.mean(errors))


def visualize_trajectory(
    env: VFormationEnv, mappo: MAPPO, save_path: str,
    obs_rms: RunningMeanStd | None = None,
):
    """학습된 policy로 1 episode rollout 후 trajectory 저장 (T2.3)."""
    saved_rng = env.rng
    obs = env.reset(seed=999)
    trajectory = [env.positions.copy()]
    formation_errors = []

    for _ in range(env.max_steps):
        obs_in = {i: obs_rms.normalize(obs[i]) for i in obs} if obs_rms else obs
        actions = mappo.get_deterministic_actions(obs_in)
        obs, _, dones, infos = env.step(actions)
        trajectory.append(env.positions.copy())
        formation_errors.append(
            np.mean([infos[i]["formation_error"] for i in range(env.n_agents)])
        )
        if all(dones.values()):
            break

    env.render(show=False, save_path=save_path, trajectory=trajectory)
    env.rng = saved_rng  # training rng 복원
    return np.mean(formation_errors)


def plot_learning_curves(
    ep_returns: list,
    ep_errors: list,
    seed: int,
    save_path: str,
    window: int = 25,
):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"MAPPO — seed={seed}", fontsize=12)

    for ax, (data, title, ylabel, color) in zip(axes, [
        (ep_returns, "Episode Return",           "Return",    "steelblue"),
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
# Train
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n{'='*60}")
    print(f"MAPPO Training | seed={args.seed} | device={device} | N={args.n_agents}")
    print(f"episodes={args.n_episodes} | save → {save_dir}")
    print(f"{'='*60}")

    env     = VFormationEnv(n_agents=args.n_agents, max_steps=100, seed=args.seed,
                            lambda_forward=args.lambda_forward,
                            formation=args.formation, graph_type=args.graph_type, k_obs=args.k_obs)
    mappo = MAPPO(
        obs_dim=env.obs_dim,
        act_dim=env.act_dim,
        n_agents=env.n_agents,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        lr=3e-4,                         # 1e-3 → 3e-4: 후반 학습 불안정 방지
        n_epochs=4,                      # 10 → 4: per-batch policy drift 감소
        n_critic_epochs=args.n_critic_epochs,  # Fix 5: 크리틱 전용 epoch
        value_coeff=0.5,
        entropy_coeff=args.entropy_coeff,
        max_grad_norm=0.5,
        device=device,
    )

    # reward scaling: 에피소드 리턴 규모를 [-1, 0.1] 수준으로 낮춰 critic 안정화
    # 미적용 시 critic loss ≈ 16000 (MSE(0, -200)) → NaN 발생
    reward_scale = args.reward_scale

    # 관측 정규화: seed마다 다른 초기 정책 → 다른 obs 분포 → critic 불안정 방지
    obs_rms = RunningMeanStd(shape=(env.obs_dim,))

    ep_returns: list[float] = []
    ep_errors: list[float] = []
    eval_log: list[tuple[int, float]] = []   # (episode, deterministic eval error)
    start_time = time.time()

    # ── 학습 전 초기 deterministic eval (random policy baseline) ─────────────
    init_eval_fe = run_eval(env, mappo, n_eps=5, obs_rms=obs_rms)
    eval_log.append((0, init_eval_fe))
    writer.add_scalar("eval/formation_error", init_eval_fe, 0)
    print(f"[초기 eval] deterministic policy formation error: {init_eval_fe:.3f} m")

    header = f"{'Episode':>8} {'Return':>10} {'FormErr':>10} {'EvalErr':>9} {'ActorL':>9} {'CritL':>9} {'Entropy':>9}"
    print(header)
    print("-" * 72)

    for ep in range(1, args.n_episodes + 1):
        # 1. Rollout
        buffer, next_val, fe_steps = collect_episode(env, mappo, obs_rms=obs_rms)

        # obs_rms 업데이트: raw obs로 running mean/std 갱신
        obs_rms.update(buffer["raw_obs"].reshape(-1, env.obs_dim))

        # 2. GAE (scaled rewards)
        adv, ret = mappo.compute_gae(
            buffer["rewards"] * reward_scale, buffer["values"], next_val, buffer["dones"]
        )

        # 3. Update
        losses = mappo.update({
            "obs":        buffer["obs"],
            "actions":    buffer["actions"],
            "log_probs":  buffer["log_probs"],
            "advantages": adv,
            "returns":    ret,
        })

        ep_ret = float(buffer["rewards"].sum(0).mean())  # 원본 스케일로 기록
        mean_fe = float(np.mean(fe_steps))
        ep_returns.append(ep_ret)
        ep_errors.append(mean_fe)

        writer.add_scalar("train/episode_return", ep_ret, ep)
        writer.add_scalar("train/formation_error", mean_fe, ep)
        writer.add_scalar("train/actor_loss",  losses["actor_loss"],  ep)
        writer.add_scalar("train/critic_loss", losses["critic_loss"], ep)
        writer.add_scalar("train/entropy",     losses["entropy"],     ep)

        # Deterministic eval: stochastic 학습 곡선은 entropy에 오염됨 → 별도 측정
        eval_fe_str = "     -"
        if ep % args.eval_interval == 0:
            eval_fe = run_eval(env, mappo, n_eps=5, obs_rms=obs_rms)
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
                f"{losses['critic_loss']:>9.4f} "
                f"{losses['entropy']:>9.4f}  "
                f"[{elapsed:.0f}s]"
            )

    # ── 저장 ──────────────────────────────────────────────────────────────────
    mappo.save(os.path.join(ckpt_dir, "final.pt"))

    plot_learning_curves(
        ep_returns, ep_errors, args.seed,
        save_path=os.path.join(save_dir, "learning_curve.png"),
    )

    traj_fe = visualize_trajectory(
        env, mappo, save_path=os.path.join(save_dir, "trajectory.png"),
        obs_rms=obs_rms,
    )

    # ── Sanity check (deterministic eval 기준) ────────────────────────────────
    # stochastic 학습 에피소드는 entropy에 오염돼 측정 불가:
    #   - 초기 10 ep avg가 낮은 건 초기화 노이즈(±0.5m)가 작아서일 뿐
    #   - ep_errors[:10] vs [-10:] 비교는 entropy 수준 변화에 따라 misleading
    # 대신 deterministic eval log를 사용해 순수 policy 품질 변화를 측정.
    init_fe_eval  = eval_log[0][1]
    final_fe_eval = eval_log[-1][1]
    reduction_eval = (init_fe_eval - final_fe_eval) / (init_fe_eval + 1e-8) * 100.0

    writer.close()

    print(f"\n{'─'*60}")
    print(f"Saved: {save_dir}/learning_curve.png | trajectory.png")
    print(f"\n=== Phase 2 Sanity Check (deterministic eval 기준) ===")
    print(f"  초기 eval (random policy):  {init_fe_eval:.3f} m  [ep=0]")
    print(f"  최종 eval (학습 후):         {final_fe_eval:.3f} m  [ep={eval_log[-1][0]}]")
    print(f"  Reduction: {reduction_eval:.1f}%")
    print(f"  Trajectory mean error: {traj_fe:.3f} m")
    passed = reduction_eval > 50.0
    print(f"  결과 (>50% 감소): {'✅ PASS' if passed else '❌ FAIL — 환경/reward 재검토 필요'}")

    result = {
        "seed":          args.seed,
        "init_fe_eval":  init_fe_eval,
        "final_fe_eval": final_fe_eval,
        "reduction_pct": reduction_eval,
        "passed":        passed,
    }

    from src.utils.experiment_log import write_experiment_log
    write_experiment_log(run_dir, algo_name="MAPPO", args=args, result=result)

    return {**result, "ep_returns": ep_returns, "ep_errors": ep_errors, "eval_log": eval_log}


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MAPPO sanity check for V-formation")
    parser.add_argument("--seed",          type=int,   default=0)
    parser.add_argument("--n_agents",      type=int,   default=3,
                        help="에이전트 수. 기본 3 (N=5,7 확장 실험용)")
    parser.add_argument("--n_episodes",    type=int,   default=500)
    parser.add_argument("--log_interval",  type=int,   default=50)
    parser.add_argument("--eval_interval", type=int,   default=50,
                        help="결정론적 eval 주기 (episodes). 기본 50")
    parser.add_argument("--reward_scale",  type=float, default=0.1,
                        help="보상 스케일링 (critic 학습 안정화용). 기본 0.1 (SNR 개선: 0.01 대비 advantage signal 10x)")
    parser.add_argument("--lambda_forward", type=float, default=0.0,
                        help="전진 보상 계수. Sanity check: 0.0 (경계 퇴화 방지). 기본 0.0")
    parser.add_argument("--entropy_coeff",  type=float, default=0.0,
                        help="entropy 정규화 계수. 기본 0.0 (formation task는 정밀 제어가 필요, entropy 정규화 불필요)")
    parser.add_argument("--n_critic_epochs", type=int, default=30,
                        help="크리틱 전용 업데이트 epoch 수. 기본 30 (엑터 4 epochs 대비 높아 비정상 타깃 추적)")
    parser.add_argument("--formation",   type=str, default="v",
                        help="대형: 'v'(기존 소규모) | 'grid'(확장형 large-N trend-test)")
    parser.add_argument("--graph_type",  type=str, default="full",
                        help="국소 관측 이웃 그래프: 'full'|'ring'|'grid' (k_obs와 함께)")
    parser.add_argument("--k_obs",       type=int, default=None,
                        help="국소 관측 이웃 수. set이면 obs_dim=6+4k (N-무관). None=전체 이웃")
    parser.add_argument("--save_dir",  type=str, default="results/mappo")
    parser.add_argument("--run_id",   type=str, default=None,
                        help="실험 Run ID (기본: 자동 타임스탬프). 여러 seed를 같은 run으로 묶으려면 동일한 값을 지정한다.")
    parser.add_argument("--note",     type=str, default="",
                        help="실험 목적 메모 (experiment.md에 기록)")
    args = parser.parse_args()

    train(args)
