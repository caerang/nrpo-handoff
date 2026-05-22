"""
실험 결과를 타임스탬프 폴더 아래 experiment.md / experiment_results.json 으로 기록한다.

폴더 구조:
  {base_save_dir}/{run_id}/
    seed_0/   ← 학습 결과 (checkpoints, logs, png)
    seed_1/
    seed_2/
    experiment.md            ← 사람이 읽는 실험 로그 (seed마다 업데이트)
    experiment_results.json  ← seed별 결과 누적 저장소 (experiment.md 소스)
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any


# 마크다운에서 생략할 아규먼트 키
_SKIP_KEYS = {"save_dir", "run_id", "note", "log_interval", "eval_interval", "seed"}


def write_experiment_log(
    run_dir: str,
    algo_name: str,
    args: Any,      # argparse.Namespace
    result: dict,
) -> None:
    """run_dir 아래 experiment.md / experiment_results.json을 생성하거나 업데이트한다.

    - 첫 번째 seed 실행 시 파일을 새로 만든다.
    - 이후 seed는 기존 JSON에 결과를 추가한 뒤 마크다운을 재렌더링한다.
    """
    os.makedirs(run_dir, exist_ok=True)

    json_path = os.path.join(run_dir, "experiment_results.json")
    md_path   = os.path.join(run_dir, "experiment.md")

    # 기존 seed 결과 불러오기
    all_results: dict[str, dict] = {}
    if os.path.exists(json_path):
        with open(json_path, encoding="utf-8") as f:
            all_results = json.load(f)

    # 현재 seed 결과 추가 (seed 키는 문자열로 통일)
    seed = str(result.get("seed", getattr(args, "seed", "?")))
    all_results[seed] = result

    # JSON 저장
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)

    # 마크다운 렌더링
    _render_markdown(md_path, algo_name, args, all_results)


# ──────────────────────────────────────────────────────────────────────────────
# 내부 렌더러
# ──────────────────────────────────────────────────────────────────────────────

def _render_markdown(
    md_path: str,
    algo_name: str,
    args: Any,
    all_results: dict[str, dict],
) -> None:
    run_id = os.path.basename(os.path.dirname(md_path))
    args_dict = vars(args) if hasattr(args, "__dict__") else {}
    note = args_dict.get("note", "")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []

    # ── 헤더 ──────────────────────────────────────────────────────────────────
    lines += [
        f"# 실험 로그: {algo_name}",
        "",
        f"> **알고리즘**: {algo_name}  ",
        f"> **Run ID**: `{run_id}`  ",
        f"> **마지막 업데이트**: {now_str}",
        "",
        "---",
        "",
    ]

    # ── 실험 목적 ─────────────────────────────────────────────────────────────
    lines += [
        "## 실험 목적",
        "",
        note if note else "*(실험 시작 시 `--note` 인수로 목적을 기록할 수 있습니다)*",
        "",
        "---",
        "",
    ]

    # ── 설정 ──────────────────────────────────────────────────────────────────
    lines += ["## 설정", "", "| 파라미터 | 값 |", "|---------|-----|"]
    for k, v in sorted(args_dict.items()):
        if k not in _SKIP_KEYS:
            lines.append(f"| `{k}` | {v} |")
    lines += ["", "---", ""]

    # ── Seed별 결과 ───────────────────────────────────────────────────────────
    lines += ["## Seed별 결과", ""]
    _has_best_eval = "best_eval_fe" in next(iter(all_results.values()), {})

    for s in sorted(all_results.keys(), key=lambda x: int(x)):
        r = all_results[s]
        passed = r.get("passed", False)
        badge = "✅ PASS" if passed else "❌ FAIL"
        lines.append(f"### Seed {s} — {badge}")
        lines.append("")

        init = r.get("init_fe_eval", r.get("init_fe", "?"))
        if isinstance(init, float):
            lines.append(f"- 초기 eval: **{init:.3f} m**")
        else:
            lines.append(f"- 초기 eval: **{init} m**")

        if _has_best_eval:
            best    = r.get("best_eval_fe", "?")
            best_ep = r.get("best_eval_ep", "?")
            best_pct = r.get("reduction_best", 0)
            final   = r.get("final_fe_eval", "?")
            final_pct = r.get("reduction_final", 0)
            if isinstance(best, float):
                lines.append(f"- 최고 eval: **{best:.3f} m** (ep{best_ep}) → **{best_pct:.1f}%** 감소")
            lines.append(f"- 최종 eval: {final:.3f} m → {final_pct:.1f}% 감소")
        else:
            final   = r.get("final_fe_eval", "?")
            pct     = r.get("reduction_pct", 0)
            if isinstance(final, float):
                lines.append(f"- 최종 eval: **{final:.3f} m** → **{pct:.1f}%** 감소")
        lines.append("")

    lines += ["---", ""]

    # ── 결과 요약표 ───────────────────────────────────────────────────────────
    lines += ["## 결과 요약", ""]

    if _has_best_eval:
        lines += [
            "| Seed | 초기 | 최고 eval (ep) | Best 감소율 | 최종 | 판정 |",
            "|------|------|--------------|-----------|------|------|",
        ]
        for s in sorted(all_results.keys(), key=lambda x: int(x)):
            r = all_results[s]
            init    = r.get("init_fe_eval", 0)
            best    = r.get("best_eval_fe", 0)
            best_ep = r.get("best_eval_ep", "?")
            best_pct = r.get("reduction_best", 0)
            final   = r.get("final_fe_eval", 0)
            badge   = "✅" if r.get("passed") else "❌"
            lines.append(
                f"| {s} | {init:.3f}m | {best:.3f}m (ep{best_ep})"
                f" | **{best_pct:.1f}%** | {final:.3f}m | {badge} |"
            )
    else:
        lines += [
            "| Seed | 초기 | 최종 eval | 감소율 | 판정 |",
            "|------|------|---------|--------|------|",
        ]
        for s in sorted(all_results.keys(), key=lambda x: int(x)):
            r = all_results[s]
            init  = r.get("init_fe_eval", 0)
            final = r.get("final_fe_eval", 0)
            pct   = r.get("reduction_pct", 0)
            badge = "✅" if r.get("passed") else "❌"
            lines.append(
                f"| {s} | {init:.3f}m | {final:.3f}m | **{pct:.1f}%** | {badge} |"
            )

    lines.append("")
    n_pass  = sum(1 for r in all_results.values() if r.get("passed"))
    n_total = len(all_results)
    status  = "" if n_total == 3 else " *(진행 중)*"
    lines.append(f"**통과: {n_pass}/{n_total} seeds{status}**")
    lines.append("")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
