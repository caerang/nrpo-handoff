"""
NRPO 학습 스크립트 — Phase 4.

실행 (단일 seed):
    docker compose run --rm swarm-grpo python src/train_nrpo.py --seed 0

실행 (3 seeds 순차, 같은 run 폴더로 묶기):
    RUN_ID=$(date +%Y-%m-%d_%H-%M-%S)
    docker compose run --rm swarm-grpo bash -c \\
      "for seed in 0 1 2; do
         python src/train_nrpo.py --seed \\$seed --run_id $RUN_ID \\
           --note 'N=5 full graph, lr decay 실험';
       done"

결과 저장 구조:
    {save_dir}/{run_id}/
        seed_0/  seed_1/  seed_2/      ← 체크포인트·학습 곡선
        experiment.md                  ← 실험 로그 (seed마다 업데이트)
        experiment_results.json        ← 원시 결과 (마크다운 소스)

통과 기준: 1000 episodes 내 formation error 50% 이상 감소 (best eval 기준).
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
from src.algorithms.nrpo import (
    NRPO, make_neighbor_graph, compute_nrpo_advantages, compute_self_advantages,
)
from src.utils.parallel_envs import collect_parallel_rollouts
from src.utils.running_stats import RunningMeanStd


# ──────────────────────────────────────────────────────────────────────────────
# 평가 / 시각화 헬퍼  (train_m2grpo.py와 동일 구조)
# ──────────────────────────────────────────────────────────────────────────────

def run_eval(
    env: VFormationEnv,
    agent: NRPO,
    n_eps: int = 5,
    obs_rms: RunningMeanStd | None = None,
) -> float:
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
    agent: NRPO,
    save_path: str,
    obs_rms: RunningMeanStd | None = None,
):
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
    fig.suptitle(f"NRPO — seed={seed}", fontsize=12)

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
    print(f"NRPO Training | seed={args.seed} | device={device_str} | N={args.n_agents}")
    print(f"episodes={args.n_episodes} | G={args.G} | graph={args.graph_type}")
    kl_str = f" | kl_coeff={args.kl_coeff} ref_interval={args.kl_ref_update_interval}" if args.kl_coeff > 0 else ""
    print(f"lr={args.lr} | adv_clip={args.adv_clip}{kl_str}")
    print(f"baseline={args.baseline} | self_level={args.self_level} | sigma_mode={args.sigma_mode} | alpha={args.alpha} | signal_mode={args.signal_mode}")
    print(f"save → {save_dir}")
    print(f"{'='*60}")

    envs = [
        VFormationEnv(n_agents=args.n_agents, max_steps=100, seed=args.seed * 100 + j,
                      lambda_forward=args.lambda_forward, lambda_disturbance=args.lambda_disturbance,
                      formation=args.formation, graph_type=args.graph_type, k_obs=args.k_obs)
        for j in range(args.G)
    ]
    eval_env = VFormationEnv(n_agents=args.n_agents, max_steps=100, seed=args.seed,
                             formation=args.formation, graph_type=args.graph_type, k_obs=args.k_obs)

    neighbor_graph = make_neighbor_graph(envs[0].n_agents, args.graph_type)

    agent = NRPO(
        obs_dim=envs[0].obs_dim,
        act_dim=envs[0].act_dim,
        n_agents=envs[0].n_agents,
        neighbor_graph=neighbor_graph,
        G=args.G,
        clip_eps=0.2,
        lr=args.lr,
        n_epochs=args.n_epochs,
        max_grad_norm=0.5,
        entropy_coeff=args.entropy_coeff,
        kl_coeff=args.kl_coeff,
        device=device_str,
    )

    obs_rms = RunningMeanStd(shape=(envs[0].obs_dim,))

    ep_returns: list[float] = []
    ep_errors:  list[float] = []
    eval_log:   list[tuple[int, float]] = []
    best_eval_fe = float("inf")
    best_eval_ep = 0
    start_time = time.time()

    init_eval_fe = run_eval(eval_env, agent, n_eps=5, obs_rms=obs_rms)
    eval_log.append((0, init_eval_fe))
    writer.add_scalar("eval/formation_error", init_eval_fe, 0)
    print(f"[초기 eval] deterministic policy formation error: {init_eval_fe:.3f} m")

    decay_ep = args.n_episodes // 2
    lr_decayed = False
    running_scale = None   # sigma_mode='running'의 EMA 분모 스케일 (PopArt식)

    header = (
        f"{'Episode':>8} {'Return':>10} {'FormErr':>10} "
        f"{'EvalErr':>9} {'ActorL':>9} {'Entropy':>9}"
    )
    print(header)
    print("-" * 60)

    for ep in range(1, args.n_episodes + 1):
        # lr decay: 학습 중반에 lr × lr_decay_factor 적용 (드리프트 방지)
        if not lr_decayed and ep == decay_ep and args.lr_decay < 1.0:
            for pg in agent.optimizer.param_groups:
                pg["lr"] *= args.lr_decay
            lr_decayed = True
            print(f"  [ep={ep}] lr decay: {args.lr:.1e} → {args.lr * args.lr_decay:.1e}")

        # 1. G개 환경 병렬 rollout → rewards [G, T, N] (step-level)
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

        # 2. advantage 계산
        #    baseline=self: M²GRPO식 G축 self-baseline (이웃 없음, 귀인 실험용)
        #    baseline=neighbor(기존): 이웃-상대 잔차, 분모=sigma_mode로 선택
        if args.baseline == "self":
            advantages, adv_stats = compute_self_advantages(
                buf["rewards"], eps=1e-8, adv_clip=args.adv_clip,
                return_stats=True, signal_mode=args.signal_mode, self_level=args.self_level)
        elif args.sigma_mode == "running":
            if running_scale is None:   # 첫 ep: 배치 스케일로 부트스트랩
                advantages, adv_stats = compute_nrpo_advantages(
                    buf["rewards"], neighbor_graph, eps=1e-8, adv_clip=args.adv_clip,
                    return_stats=True, sigma_mode="global",
                    alpha=args.alpha, signal_mode=args.signal_mode)
                running_scale = adv_stats["resid_std"]
            else:                        # lagging EMA 분모 → 잔차가 줄면 advantage도 0으로
                advantages, adv_stats = compute_nrpo_advantages(
                    buf["rewards"], neighbor_graph, eps=1e-8, adv_clip=args.adv_clip,
                    return_stats=True, sigma_mode="fixed", sigma_scale=running_scale,
                    alpha=args.alpha, signal_mode=args.signal_mode)
                running_scale = (args.sigma_ema_decay * running_scale
                                 + (1.0 - args.sigma_ema_decay) * adv_stats["resid_std"])
        else:
            advantages, adv_stats = compute_nrpo_advantages(
                buf["rewards"], neighbor_graph, eps=1e-8, adv_clip=args.adv_clip,
                return_stats=True, sigma_mode=args.sigma_mode,
                alpha=args.alpha, signal_mode=args.signal_mode)

        # 3. PPO-clip + KL update
        losses = agent.update({
            "obs":        buf["obs"],
            "actions":    buf["actions"],
            "log_probs":  buf["log_probs"],
            "advantages": advantages,
        })

        # KL reference policy 주기적 갱신
        if args.kl_coeff > 0 and ep % args.kl_ref_update_interval == 0:
            agent.update_reference()

        mean_ret = float(buf["returns"].mean())
        mean_fe  = float(np.mean(buf["formation_errors"]))
        ep_returns.append(mean_ret)
        ep_errors.append(mean_fe)

        writer.add_scalar("train/episode_return", mean_ret, ep)
        writer.add_scalar("train/formation_error", mean_fe, ep)
        writer.add_scalar("train/actor_loss",  losses["actor_loss"], ep)
        writer.add_scalar("train/entropy",     losses["entropy"],    ep)
        if "kl_loss" in losses:
            writer.add_scalar("train/kl_loss", losses["kl_loss"], ep)

        # A3b: Signal Degradation 학습-시점 곡선 (σ 붕괴 → adv/grad noise 증폭 추적)
        writer.add_scalar("train/nbr_sigma", adv_stats["nbr_sigma"], ep)
        writer.add_scalar("train/adv_std",   losses["adv_std"],      ep)
        writer.add_scalar("train/grad_norm", losses["grad_norm"],    ep)
        writer.add_scalar("train/log_std",   losses["log_std"],      ep)

        eval_fe_str = "     -"
        if ep % args.eval_interval == 0:
            eval_fe = run_eval(eval_env, agent, n_eps=5, obs_rms=obs_rms)
            eval_log.append((ep, eval_fe))
            writer.add_scalar("eval/formation_error", eval_fe, ep)
            eval_fe_str = f"{eval_fe:>6.3f}"

            # best eval 추적: 개선 시 best.pt 저장
            if eval_fe < best_eval_fe:
                best_eval_fe = eval_fe
                best_eval_ep = ep
                agent.save(os.path.join(ckpt_dir, "best.pt"))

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

    init_fe_eval   = eval_log[0][1]
    final_fe_eval  = eval_log[-1][1]
    # eval이 한 번도 실행되지 않은 경우 (n_episodes < eval_interval) best = final
    if best_eval_fe == float("inf"):
        best_eval_fe = final_fe_eval
        best_eval_ep = args.n_episodes
    reduction_best  = (init_fe_eval - best_eval_fe)  / (init_fe_eval + 1e-8) * 100.0
    reduction_final = (init_fe_eval - final_fe_eval) / (init_fe_eval + 1e-8) * 100.0

    writer.close()

    print(f"\n{'─'*60}")
    print(f"Saved: {save_dir}/learning_curve.png | trajectory.png")
    print(f"\n=== Phase 4 Sanity Check (deterministic eval 기준) ===")
    print(f"  초기 eval (random policy):  {init_fe_eval:.3f} m  [ep=0]")
    print(f"  최고 eval (학습 중 최저점): {best_eval_fe:.3f} m  [ep={best_eval_ep}]  ← best.pt 저장")
    print(f"  최종 eval (학습 후):         {final_fe_eval:.3f} m  [ep={eval_log[-1][0]}]")
    print(f"  Best Reduction:  {reduction_best:.1f}%")
    print(f"  Final Reduction: {reduction_final:.1f}%")
    # best eval 기준: 정책이 학습 중 50%+ 감소를 달성했는가?
    passed = reduction_best > 50.0
    print(f"  결과 (best >50% 감소): {'✅ PASS' if passed else '❌ FAIL'}")

    result = {
        "seed":            args.seed,
        "init_fe_eval":    init_fe_eval,
        "best_eval_fe":    best_eval_fe,
        "best_eval_ep":    best_eval_ep,
        "final_fe_eval":   final_fe_eval,
        "reduction_best":  reduction_best,
        "reduction_final": reduction_final,
        "passed":          passed,
    }

    # 실험 로그 기록 (experiment.md / experiment_results.json)
    from src.utils.experiment_log import write_experiment_log
    write_experiment_log(run_dir, algo_name="NRPO", args=args, result=result)

    return result


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NRPO training for V-formation")
    parser.add_argument("--seed",          type=int,   default=0)
    parser.add_argument("--n_agents",      type=int,   default=3,
                        help="에이전트 수 (기본 3). N=5 실험: --n_agents 5")
    parser.add_argument("--n_episodes",    type=int,   default=1000)
    parser.add_argument("--G",             type=int,   default=10)
    parser.add_argument("--n_epochs",      type=int,   default=4)
    parser.add_argument("--graph_type",    type=str,   default="full",
                        help="이웃 그래프: 'full'|'ring'|'grid'. NRPO advantage + (k_obs set 시) 국소 관측에 공통 사용")
    parser.add_argument("--formation",     type=str,   default="v",
                        help="대형: 'v'(기존 소규모) | 'grid'(확장형 large-N trend-test)")
    parser.add_argument("--k_obs",         type=int,   default=None,
                        help="국소 관측 이웃 수. set이면 obs_dim=6+4k (N-무관). None=전체 이웃")
    parser.add_argument("--log_interval",  type=int,   default=50)
    parser.add_argument("--eval_interval", type=int,   default=50)
    parser.add_argument("--reward_scale",  type=float, default=0.1)
    parser.add_argument("--lambda_forward", type=float, default=0.0)
    parser.add_argument("--lambda_disturbance", type=float, default=0.0,
                        help="공간-공통(common-mode) 보상 외란 강도(학습 env만). >0이면 differential-mode regime")
    parser.add_argument("--lr",             type=float, default=3e-4,
                        help="Actor learning rate. 기본 3e-4 (1e-3·5e-4는 entropy 급감·발산)")
    parser.add_argument("--entropy_coeff",  type=float, default=0.0)
    parser.add_argument("--adv_clip",       type=float, default=5.0,
                        help="NRPO advantage 클리핑 범위. 0=비활성. 기본 5.0")
    parser.add_argument("--kl_coeff",      type=float, default=0.0,
                        help="KL regularization 계수. 0=비활성. 기본 0.0 (Signal Degradation 방지: 0.01 권장)")
    parser.add_argument("--kl_ref_update_interval", type=int, default=50,
                        help="KL reference policy 갱신 주기 (episodes). 기본 50")
    parser.add_argument("--lr_decay",      type=float, default=0.1,
                        help="n_episodes//2 시점 lr 감소 비율. 1.0=비활성. 기본 0.1")
    parser.add_argument("--sigma_mode", type=str, default="neighbor",
                        choices=["neighbor", "global", "running"],
                        help="advantage 분모: neighbor(기존,붕괴)|global(배치 스칼라)|running(잔차 std EMA)")
    parser.add_argument("--sigma_ema_decay", type=float, default=0.99,
                        help="sigma_mode=running의 EMA decay (클수록 분모가 더 천천히 변함)")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="A1: neighbor-mean 계수. 1.0=기존(common 제거), <1=부분 복원(공통 계수 1−α)")
    parser.add_argument("--signal_mode", type=str, default="level",
                        choices=["level", "improvement"],
                        help="C1: advantage 비교 신호. level=r(기존)|improvement=Δr(시간차, backwards-credit 완화)")
    parser.add_argument("--baseline", type=str, default="neighbor",
                        choices=["neighbor", "self"],
                        help="baseline 종류: neighbor(기존, 이웃-상대)|self(M²GRPO식 G축 self-baseline, 귀인 실험). "
                             "self는 alpha/sigma_mode 무시(자체 G축 z-score), signal_mode/self_level 사용")
    parser.add_argument("--self_level", type=str, default="step",
                        choices=["step", "episode"],
                        help="baseline=self일 때 credit 해상도: step(per-step dense)|episode(M²GRPO식, 통제비교용)")
    parser.add_argument("--save_dir",  type=str, default="results/nrpo")
    parser.add_argument("--run_id",   type=str, default=None,
                        help="실험 Run ID (기본: 자동 타임스탬프 YYYY-MM-DD_HH-MM-SS). "
                             "여러 seed를 같은 run으로 묶으려면 동일한 값을 지정한다.")
    parser.add_argument("--note",     type=str, default="",
                        help="실험 목적 메모 (experiment.md에 기록)")
    args = parser.parse_args()

    train(args)
