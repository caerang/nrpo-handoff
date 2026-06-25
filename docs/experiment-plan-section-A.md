# NRPO 논문 보완 실험 계획서 — Section A (A1~A8)

작성일: 2026-06-17
작성자: experiment-architect
기준 문서: `docs/paper-revision-workplan-by-experiment-dependency.md` (A. 추가 실험 후 보완 항목)
정합 참조: `_workspace/00_director_direction.md` (PI 방향 검토, 우선순위 1 = best/final footing 통일)

이 문서는 A1~A8 각각에 대해 **(1) 상세 실험 절차·방법, (2) 현재 구현으로 실행 가능 여부(코드 근거), (3) 구현 계획**을 제시한다.
모든 feasibility 판정은 아래 코드를 직접 읽고 파일:라인 근거로 작성했다.

근거 코드(읽음):
- `src/algorithms/nrpo.py` — `make_neighbor_graph`(L36-49), `compute_nrpo_advantages`(L56-91), `NRPO.update`(L183-278)
- `src/algorithms/m2grpo.py` — `compute_episode_returns`(L30-41), `compute_magrpo_advantages`(L44-55), `M2GRPO.update`(L126-188)
- `src/algorithms/mappo.py` — `SharedActor`(L25-73, `log_std` L38), `MAPPO`(L99-)
- `src/train_nrpo.py` — argparse(L340-369), 학습 루프(L209-283), 로깅 scalar(L252-257), 결과 dict(L319-328)
- `src/train_m2grpo.py`, `src/train_mappo.py` — argparse·env-steps·로깅
- `src/utils/parallel_envs.py` — `collect_parallel_rollouts`(반환에 `rewards [G,T,N]` + `returns [G,N]` 둘 다, L100-108)
- `src/envs/v_formation_env.py` — `obs_dim`(L84), `_compute_rewards`(L268-298), `_build_formation_offsets`(L41-53)
- `src/utils/experiment_log.py` — 저장 필드
- `results/.../experiment_results.json` — 저장 필드: `init_fe_eval, best_eval_fe, best_eval_ep, final_fe_eval, reduction_best, reduction_final, passed`

---

## 요약 판단표

| 항목 | 분류 | 실험 필요 | 현재 실행 가능 여부 | 선행 의존 | 예상 비용 |
|---|---|---|---|---|---|
| **A1** 동일 조건 알고리즘 비교 | 국내 학회 전(강력 권장) | 예(재학습) | **부분 가능** — 학습 코드 모두 존재, MAPPO 1M 재학습·업데이트빈도 통제만 추가 | A2(재집계 로직) | 재학습 ~6~10 GPU-h, 구현 S |
| **A2** Best/Final/Drift 동시 보고 | 국내 학회 전(권장) | 부분(재집계) | **부분 가능** — best/final은 JSON에 있음, last-window mean만 미저장(tensorboard 추출) | 없음(최선두) | 재학습 0, 구현 S |
| **A3** Signal Degradation 보조 지표 | 국내 학회 전(강력 권장) | 예(로깅+소규모 재학습) | **부분 가능** — adv std/grad norm/log_std **미로깅**, 로깅 패치 필요 | 없음(A4 선행) | 재학습 N=5 2조건×3seed ~3 GPU-h, 구현 M |
| **A4** KL Ablation 재정리 | 국내 학회 전(권장) | 부분(재집계+1조건 재학습) | **부분 가능** — β=0/0.01/0.1 run 존재, drift는 derivable, entropy 변화량은 A3 로깅 후 | A3(entropy/log_std 로깅) | 재학습 0~3 GPU-h, 구현 S |
| **A5** Agent Count vs Degree 분리 | 저널 확장용 | 예 | **불가능(구현 필요)** — `make_neighbor_graph`가 `full`만 지원, 관측·advantage 이웃 불일치 설계 필요 | A3(지표) | 재학습 5+ 토폴로지×3seed ~15 GPU-h, 구현 L |
| **A6** Step vs Return-to-go 2×2 | 저널 확장용 | 예 | **부분 가능** — `collect_parallel_rollouts`가 step+episode 둘 다 수집, 2개 빈 셀 advantage 변형만 구현 | A1(동일 protocol) | 재학습 2셀×3seed ~6 GPU-h, 구현 M |
| **A7** Seed/통계 확장 | 저널 확장용 | 예 | **가능** — seed 인자 존재, 재집계 스크립트만 추가(bootstrap CI) | A1·A2 protocol 확정 | 재학습 대표조건 ×(5~10 seed) ~10~20 GPU-h, 구현 S |
| **A8** Task/환경 일반화 | 저널 확장용 | 예 | **불가능(구현 필요)** — env가 V-formation 고정 offset만, line/circle/moving·noise/delay/packet-loss/obstacle 미구현 | A1 protocol | env 확장 + 재학습 ~20+ GPU-h, 구현 L |

> GPU-h 추정 기준: NRPO/M²GRPO 1 run(1000ep, G=10, N=5) ≈ 0.7~1.0 GPU-h (CPU rollout + GPU update, 기존 로그상 단일 seed 수십 분). MAPPO 1M(=n_episodes 10000) ≈ 2~3 GPU-h. 환경(RTX 6000 Ada ×4)에서 seed 병렬 가능.

---

## A1. 동일 조건 알고리즘 비교

**분류: 국내 학회 제출 전 — 강력 권장 (PI 우선순위 1, `00_director_direction.md` D1 최우선)**

### (1) 상세 실험 절차·방법

**목적:** "MAPPO=50k / M²GRPO·NRPO=1M, NRPO=best / 나머지=final"의 이중 비대칭(budget + checkpoint)을 제거하여 공정 비교표를 만든다.

**대상 알고리즘 (N=5 고정):**
1. MAPPO
2. M²GRPO
3. NRPO (KL 없음, β=0)
4. NRPO+KL (β=0.1) ← 대표

**통제 변수 (모두 동일):**
- env-steps 예산: **1M** (NRPO/M²GRPO는 1000ep×G10×T100=1M로 이미 동일; MAPPO는 1env×T100이므로 **n_episodes=10000**으로 재학습)
- seeds: 최소 3 (0,1,2). A7로 5~10 확장 가능
- eval interval: 50 episode → **env-step 기준으로 환산해 통일** (MAPPO는 50ep=5k step마다, NRPO/M²GRPO는 50ep=50k step마다 평가 → eval 시점을 step 축으로 맞추거나, 동일 step grid에서 보간)
- eval seeds: 9000~9004 (run_eval이 이미 `seed=9000+i`로 고정, train_nrpo.py:60 / train_m2grpo / train_mappo 동일 구조)
- reward_scale=0.1, n_agents=5

**업데이트 빈도 비대칭 통제 (PI 지적 #3, `00_director_direction.md` L26):**
- MAPPO는 100 transition/update, NRPO/M²GRPO는 1000/update. "MAPPO 빠름"이 빈도 덕인지 분리 위해 **두 가지 MAPPO 버전 보고**:
  - (a) MAPPO-asis: 100/update (현재 기본)
  - (b) MAPPO-batched: G=10 환경 모아 1000/update로 맞춘 변형 (선택, 부담되면 limitations로 명시)
- 최소 요건: (a)만 1M로 돌리되 본문에 "MAPPO는 update가 10× 잦다"를 명시. 이건 MAPPO에 유리한 방향이므로 NRPO 주장엔 보수적.

**지표:** Initial / Best / Final / Last-window mean(마지막 100ep eval 평균) / Best-to-final drift(=final−best) / reduction(best·final) / success seeds. 알고리즘별 mean±std.

**비교·통계:** 3 seed는 mean±std만(통계검정은 A7로). 표 + step축 학습곡선(이미 `fig_curves` 존재, 재생성).

**성공/완료 기준:**
- "MAPPO 50k vs NRPO 1M" 직접 우열 문장이 사라지고, 동일 1M·동일 checkpoint 기준 표가 생김.
- 결론 문장: "Under the matched 1M-step budget and identical best/final reporting, NRPO+KL achieves the highest best-eval reduction among the critic-free methods (M²GRPO, NRPO), while MAPPO converges faster early but with 10× more frequent updates."

### (2) 현재 구현으로 실행 가능 여부 → **부분 가능**

- 세 학습 스크립트 모두 존재하며 `--n_agents 5 --seed --run_id` 인자 보유 (train_mappo.py:363-366, train_m2grpo.py:297-301, train_nrpo.py:341-345).
- MAPPO `--n_episodes` 기본 500 (train_mappo.py:366) → **10000으로 올려 재학습 가능** (코드 변경 불필요, 인자만).
- best.pt/final.pt 모두 저장됨 (train_nrpo.py:270,285; m2grpo/mappo 동일 구조).
- **부분인 이유:** ① MAPPO에는 현재 best.pt 저장 로직이 NRPO와 동일하게 있는지 재확인 필요(있으면 OK). ② Last-window mean이 JSON에 없어 tensorboard `eval/formation_error` 곡선에서 추출해야 함(A2 의존). ③ eval grid가 episode 기준이라 step축 정렬은 후처리 스크립트 필요. ④ MAPPO-batched(1000/update) 변형은 신규 구현.

### (3) 구현 계획

- **MAPPO best.pt 확인/추가** (필요 시): `src/train_mappo.py` eval 블록(~L292)에 NRPO와 동일한 `if eval_fe < best: agent.save(best.pt)` 추가. 작업량 S.
- **재집계 스크립트** `scripts/aggregate_results.py`(신규): run_dir 리스트 입력 → 각 seed의 best/final/init/drift + tensorboard에서 last-window mean 추출 → algo별 mean±std CSV/Markdown 출력. tensorboard 읽기는 `from tensorboard.backend.event_processing import event_accumulator`. 작업량 S~M. (A2와 공유)
- **MAPPO-batched 변형(선택)**: `train_mappo.py`에 `--batch_envs G` 추가, `collect_episode`를 G회 모아 1 update. 작업량 M. **권장: 1차 제출에서는 생략하고 본문 footnote 처리.**
- **smoke test:** `--n_episodes 20 --eval_interval 10`로 4 알고리즘 각 1 seed 단시간 실행 → best/final/json 생성 + aggregate 스크립트가 표 출력하는지 확인.

---

## A2. Best/Final/Drift 동시 보고

**분류: 국내 학회 제출 전 — 권장 (PI 우선순위 1, 재실행 불요)**

### (1) 상세 실험 절차·방법

**목적:** NRPO의 best-to-final drift(불안정성)를 숨기지 않고 best와 함께 보고.

**절차 (재학습 없음, 기존 로그 재분석):**
1. 대상 run: 인벤토리(CLAUDE.md §4)의 대표 run들 — MAPPO `2026-05-22_15-36-06-mappo`, M²GRPO `2026-05-22_15-36-06`, NRPO+KL N=5 `2026-05-27_17-40-22`, NRPO no-KL `2026-05-26_15-03-48`, N=7 `2026-06-15_10-46-21` 등.
2. 각 run의 `experiment_results.json`에서 seed별 추출: `init_fe_eval, best_eval_fe, best_eval_ep, final_fe_eval, reduction_best, reduction_final`.
3. **drift gap 계산:** `drift = final_fe_eval − best_eval_fe` (또는 `reduction_best − reduction_final`). 코드 근거: 이 필드들이 JSON에 모두 존재(`results/nrpo/2026-05-27_17-40-22/experiment_results.json` 확인).
4. **last-window mean:** JSON에 없음 → 각 seed `logs/`의 tensorboard `eval/formation_error`에서 마지막 N개(예: 마지막 3개 eval = ep900,950,1000) 평균 추출.
5. algo별 mean±std 집계.

**지표:** Initial, Best, Final, Last-window mean, Drift gap, Best/Final reduction, Success seeds.

**원고 반영:** PASS 50%는 보조 지표로 강등(B9와 연결). main text는 reduction mean ± std 중심. drift는 Signal Degradation·KL 동기로 연결.

**성공/완료 기준:** 모든 알고리즘 표에 성능(best·final) + 불안정성(drift)이 동시 노출.

### (2) 현재 구현으로 실행 가능 여부 → **부분 가능**

- best/final/init/reduction은 `experiment_results.json`에 전부 존재(확인됨). drift는 derivable. → 이 부분은 **즉시 가능**.
- **부분인 이유:** Last-window mean 필드만 미저장. tensorboard event 파일에서 추출 필요. tensorboard 로그는 train_*.py가 `SummaryWriter`로 기록(train_nrpo.py:149,263 등) → eval scalar 존재 확정.

### (3) 구현 계획

- **`scripts/aggregate_results.py`** (A1과 공유): JSON 직접 파싱 + `event_accumulator`로 `eval/formation_error` 시계열 로드 → last-window mean 계산. 출력: `docs/result_summary.md` 표 + `result_summary.csv`. 작업량 S.
- **smoke test:** 기존 `2026-05-27_17-40-22`에 스크립트 실행 → 3 seed best/final/drift/last-window 표가 CLAUDE.md §4의 77.8/75.1/63.8과 일치하는지 대조.
- **선행:** 없음. **이 항목을 가장 먼저 착수** (재학습 0, A1·A3·A4 표의 토대).

---

## A3. Signal Degradation 보조 지표 추가

**분류: 국내 학회 제출 전 — 강력 권장**

### (1) 상세 실험 절차·방법

**목적:** "neighbor reward std→0 → advantage가 noise 증폭"의 핵심 주장에 **advantage 변동성·update 불안정성** 정량 근거를 추가.

**추가할 지표 (per-episode 로깅):**
- neighbor reward std: `compute_nrpo_advantages` 내부의 σ(=`sigma`, nrpo.py:85)를 episode 평균으로.
- **advantage std/variance:** `advantages` 배열(train_nrpo.py:231)의 std.
- **gradient norm:** `NRPO.update`의 `grad_norm`(nrpo.py:258)을 반환·로깅. 현재 계산만 하고 버림.
- **policy entropy / log_std:** entropy는 이미 로깅(train_nrpo.py:255). `log_std` 값(SharedActor.log_std, mappo.py:38)은 미로깅 → 추가.
- eval formation error: 이미 있음.

**대표 조건:** N=5, NRPO no-KL(β=0) vs NRPO+KL(β=0.1), 3 seed. (소규모 재학습 — 로깅 패치 후 재실행해야 새 scalar가 기록됨.)

**비교·서술:** best.pt 도달 시점 전후로 (a) reward σ 붕괴, (b) advantage variance 증가, (c) no-KL은 grad norm/entropy drift 큼 vs KL은 억제 — 를 같은 시간축에 겹쳐 `fig_sd` 보강.

**성공/완료 기준:** reward std 감소와 policy drift 사이에 "advantage variance 또는 update instability" 정량 다리가 본문/그림에 추가됨.

### (2) 현재 구현으로 실행 가능 여부 → **부분 가능 (로깅 패치 필요)**

코드 근거로 확인한 미로깅 항목:
- train_nrpo.py 로깅 scalar는 `eval/formation_error`(L263) + `train/{episode_return(L252), formation_error(L253), actor_loss(L254), entropy(L255), kl_loss(L257)}`뿐.
- **advantage std/variance: 미로깅** (advantages는 L231에서 계산 후 update로만 전달).
- **gradient norm: 미로깅** (nrpo.py:258에서 `grad_norm` 계산하나 반환 dict(L270-277)에 없음).
- **log_std: 미로깅** (mappo.py:38 파라미터 존재, 어디서도 scalar 기록 안 함).
- **neighbor reward σ: 미로깅** (compute_nrpo_advantages 내부 `sigma` L85는 함수 밖으로 안 나감).

### (3) 구현 계획

1. **`compute_nrpo_advantages` 반환 확장** (nrpo.py:56-91): 옵션 `return_stats=False` 추가 → True면 `(advantages, {"nbr_sigma_mean": ..., "adv_std": ...})` 반환. 기본 False라 기존 호출 무영향.
2. **`NRPO.update` 반환에 추가** (nrpo.py:270-277): `result["grad_norm"] = float(np.mean(grad_norms))`, `result["log_std"] = float(self.actor.log_std.mean().item())` (clamp 적용값 권장). `grad_norms` 리스트 누적은 L261 근처.
3. **train_nrpo.py 로깅 추가** (L252-257 근처): `writer.add_scalar("train/adv_std", ...)`, `train/nbr_sigma`, `train/grad_norm`, `train/log_std`.
4. **인터페이스 개요:** 모두 기존 dict/return에 키 추가 → 하위 호환. 호출부(L231,236) 시그니처만 살짝 수정.
5. **smoke test:** `--n_episodes 20 --kl_coeff 0.0` 및 `0.1` 각 1 seed 실행 → tensorboard에 4개 새 scalar가 단조 아닌 곡선으로 찍히는지 확인. 단위테스트: `compute_nrpo_advantages(..., return_stats=True)`가 stats dict 반환하는지 (tests/에 추가).
6. **작업량:** M (코드 3곳 + 재학습 2조건×3seed ≈ 3 GPU-h).
7. **선행:** A4의 entropy/log_std 변화량 보고가 이 로깅에 의존 → **A3가 A4보다 먼저** (로깅 패치 후 KL ablation 재실행 시 새 지표 동시 수집).

---

## A4. KL Ablation 재정리

**분류: 국내 학회 제출 전 — 권장**

### (1) 상세 실험 절차·방법

**목적:** KL을 "peak 향상"이 아니라 "drift 완화·update 안정화"로 재프레이밍.

**대상:** β ∈ {0, 0.01, 0.1}, N=5, 3 seed.
기존 run 매핑(CLAUDE.md §4):
- β=0: `2026-05-26_15-03-48` (1/3 PASS)
- β=0.01: `2026-05-26_17-30-07` (1/3 PASS)
- β=0.1: `2026-05-27_17-40-22` (3/3 PASS) ★

**표 항목:** best reduction / final reduction / drift gap / success seeds / (A3 로깅 후) entropy·log_std 변화량(Δ = 학습 초기→말기).

**절차:**
1. β=0, 0.01 run의 JSON·tensorboard에서 best/final/drift 추출 (재집계, 재학습 불요).
2. entropy/log_std 변화량이 필요하면 **A3 로깅 패치 후 β=0·0.01·0.1을 동일 코드로 재실행**(3조건×3seed). 기존 run엔 새 scalar 없음.
3. seed별 eval curve 겹쳐보기.

**원고 반영:** "KL=0.1은 tuned hyperparam이 아니라 Signal Degradation 완화 목적" 논리 강화. PI C3 "β=0.1 임계 효과(46→75%)"와 정합.

**성공/완료 기준:** KL의 역할이 drift gap·update 안정성 표로 제시됨.

### (2) 현재 구현으로 실행 가능 여부 → **부분 가능**

- best/final/drift: 세 β run의 JSON에서 즉시 추출 가능 (재집계).
- **부분인 이유:** entropy/log_std **변화량**을 정량 보고하려면 A3의 log_std 로깅이 선행. 현재 entropy는 로깅되나(train_nrpo.py:255) log_std는 없음. 엄밀한 "entropy 변화량"은 기존 tensorboard entropy 곡선에서 추출 가능하므로, **log_std 없이 entropy만으로도 1차 보고 가능**.

### (3) 구현 계획

- **재집계만 (1차):** `scripts/aggregate_results.py`에 β 3 run 추가 입력 → drift 표. 작업량 S. 재학습 0.
- **완전판 (2차, 권장):** A3 로깅 패치 후 β=0/0.01/0.1 재실행(3×3=9 run, ~3 GPU-h)해 log_std/grad_norm/adv_std 변화량까지 표에 추가.
- **smoke test:** aggregate 스크립트가 3 β의 drift를 출력, β=0.1의 drift가 β=0보다 작은지 확인(가설 방향).
- **선행:** A3(로깅) → A4(완전판). 1차 재집계는 A2 스크립트만 있으면 됨.

---

## A5. Agent Count와 Neighbor Degree 분리 실험

**분류: 저널 확장용**

### (1) 상세 실험 절차·방법

**목적:** 전체 agent 수 N_a 고정, neighbor degree·topology만 바꿔 "이웃 수 효과"를 agent-count confound 없이 주장.

**설정:**
- N_a = 10 고정.
- degree k ∈ {2, 4, 6, 9}.
- graph 종류: k-NN(공간 최근접), ring, random graph, radius graph, dynamic graph(매 step 재계산).
- 각 조건 N=5의 대표 하이퍼(KL=0.1) 사용, 3 seed.

**지표:** best/final/drift/Signal Degradation onset(reward σ가 임계 이하로 떨어지는 episode). 추가로 **algebraic connectivity(Fiedler value λ₂)** 와 성능 안정성 상관.

**비교:** k 또는 λ₂를 x축으로 best reduction·drift를 plot → "degree↑ → 안정성↑(단 성능 포화)" 곡선. H3를 "agent-count observation"에서 "topology degree effect"로 강화.

**성공/완료 기준:** N_a 고정 하에 degree-안정성 관계를 보고.

### (2) 현재 구현으로 실행 가능 여부 → **불가능 (구현 필요)**

코드 근거:
- `make_neighbor_graph`(nrpo.py:36-49)는 `graph_type=="full"`만 반환, 그 외 **`raise ValueError`**(L49). ring/knn/random/radius/dynamic **전부 미구현**.
- **관측 vs advantage 이웃 불일치:** env `_get_obs`(v_formation_env.py:248-266)는 `neighbors = [모든 j≠i]` → obs에 항상 **모든 타 에이전트** 블록(2*(N-1)) 포함. degree<N_a−1 이웃 그래프에서는 advantage 이웃 ≠ 관측 이웃. 이 불일치를 어떻게 둘지 설계 결정 필요(둘 중 하나):
  - (A) advantage 이웃만 제한, 관측은 전체 유지 → "credit grouping만 topology" (구현 쉬움, 권장).
  - (B) 관측도 degree로 제한 → obs_dim 가변, env 수정 필요(더 무겁고 obs_dim 변동으로 actor 재정의).

### (3) 구현 계획

1. **`make_neighbor_graph` 확장** (nrpo.py): `graph_type ∈ {full, ring, knn, random, radius, dynamic}` 지원.
   - ring: 인접 인덱스 k/2씩 양방향.
   - knn/radius: 에이전트 위치 필요 → **dynamic(step별) 또는 reset 시점 위치 기반**. step별이면 `compute_nrpo_advantages`에 `neighbor_graph`를 `[G,T,N,N]` 시변으로 받도록 확장.
   - random: seed 고정 Erdős–Rényi, connected 보장 재시도.
   - 인터페이스: `make_neighbor_graph(n_agents, graph_type, k=None, positions=None, radius=None, seed=None) -> [N,N]` (정적) 또는 헬퍼 `make_dynamic_graph(positions[G,T,N,2], graph_type, k) -> [G,T,N,N]`.
2. **`compute_nrpo_advantages` 시변 그래프 지원** (nrpo.py:56-91): `neighbor_graph` ndim==4면 step별 이웃 인덱싱(루프 또는 벡터화). 정적 호환 유지.
3. **train_nrpo.py:** `--graph_type`(이미 존재 L347) 외 `--degree_k`, `--radius` 추가. dynamic이면 rollout에서 위치 수집(parallel_envs가 positions 반환하도록 추가, 현재 미반환).
4. **positions 수집:** `collect_parallel_rollouts`(parallel_envs.py)에 `all_positions [G,T,N,2]` 추가 반환(env.positions, v_formation_env.py:90). 작업량 포함.
5. **λ₂ 계산:** `scripts/`에 networkx/numpy로 Laplacian eigen 분석.
6. **smoke test:** N_a=10, 각 graph_type로 `make_neighbor_graph` 호출 → 대각=0, 대칭(dynamic 제외), degree=k 검증 단위테스트. `--n_episodes 20`로 ring·knn 학습이 NaN 없이 도는지.
7. **작업량 L** (그래프 5종 + 시변 advantage + positions 파이프라인 + λ₂). 재학습 4 degree × (최대 5 graph) × 3 seed → 우선 ring·knn 2종만으로 축소 권장.
8. **선행:** A3(Signal Degradation onset 지표) 권장.

---

## A6. Step Reward vs Return-to-Go 2×2 Ablation

**분류: 저널 확장용**

### (1) 상세 실험 절차·방법

**목적:** NRPO 향상이 (i) spatial neighbor grouping 때문인지 (ii) instantaneous step reward 때문인지 분리.

**2×2 셀:**

| 비교 축 \ credit 신호 | Step reward | Episode / return-to-go |
|---|---|---|
| **Parallel-env grouping** (M²GRPO 축, axis=0) | **신규: parallel-env + step reward** | 기존 M²GRPO ✅ |
| **Spatial-neighbor grouping** (NRPO 축, axis=−1) | 기존 NRPO ✅ | **신규: spatial-neighbor + return-to-go** |

**신규 셀 정의:**
- **Spatial-neighbor + return-to-go:** advantage 분모·분자를 이웃(axis=−1)으로 잡되, 입력을 step reward 대신 **return-to-go** `G_{j,t}=Σ_{τ≥t} γ^{τ-t} r_{j,τ}`로. → grouping은 NRPO식, 시간신호는 episode식.
- **Parallel-env + step reward:** M²GRPO식 axis=0 정규화를 step reward `[G,T,N]`의 **각 (t) 슬라이스에 대해** 적용. → grouping은 M²GRPO식, 시간신호는 step식.

**설정:** N=5, 동일 1M budget, 3 seed, KL=0.1 동일.
**비교:** 4 셀의 best/final/drift. 2-factor 비교로 "grouping 효과"와 "step-credit 효과"를 각각 분리.

**성공/완료 기준:** 성능 향상 원인 귀속(grouping vs step-credit)이 가능.

### (2) 현재 구현으로 실행 가능 여부 → **부분 가능**

코드 근거 (유리한 사실):
- `collect_parallel_rollouts`(parallel_envs.py:100-108)가 반환 dict에 **`rewards [G,T,N]`(step)** 과 **`returns [G,N]`(discounted episode)** 둘 다 포함 → 두 신호 모두 즉시 사용 가능.
- `compute_episode_returns`(m2grpo.py:30-41)는 episode 합만. **return-to-go(시점별 누적)** 는 없음 → 신규 함수 필요.
- 기존 NRPO(spatial+step)·M²GRPO(parallel+episode) advantage 함수는 존재(nrpo.py:56, m2grpo.py:44).

**부분인 이유:** 2개 빈 셀의 advantage 변형 함수만 신규.

### (3) 구현 계획

1. **`compute_return_to_go(rewards[T,N], gamma) -> [T,N]`** (m2grpo.py 또는 nrpo.py 신규): 역방향 누적합.
2. **Spatial-neighbor + return-to-go advantage:** `compute_nrpo_advantages`를 그대로 쓰되 입력 rewards 대신 return-to-go `[G,T,N]`를 넣음 → **함수 재사용 가능, 새 함수 불요** (train 스크립트에서 입력만 교체).
3. **Parallel-env + step reward advantage:** 신규 `compute_magrpo_step_advantages(rewards[G,T,N], eps)`: 각 t에서 axis=0(환경축) z-score → `[G,T,N]`. M²GRPO의 axis=0 정규화를 step 차원으로 확장.
4. **train 스크립트:** `train_nrpo.py`에 `--credit_signal {step,rtg}`, `--grouping {neighbor,parallel}` 플래그 추가해 4 조합 분기. 또는 ablation 전용 `src/train_ablation_2x2.py` 신규(권장, 본 스크립트 오염 방지).
5. **smoke test:** 각 셀 advantage shape `[G,T,N]` 확인, 기존 NRPO/M²GRPO 셀이 기존 결과 재현하는지(회귀 테스트). `--n_episodes 20`.
6. **작업량 M.** 재학습 2 신규 셀 × 3 seed ≈ 6 GPU-h.
7. **선행:** A1(동일 protocol·budget) 확정 후 같은 footing.

---

## A7. Seed 및 통계 확장

**분류: 저널 확장용**

### (1) 상세 실험 절차·방법

**목적:** 3 seed → 5~10 seed로 robustness·통계적 유의성 확보.

**대상:** 대표 조건 우선 — NRPO+KL(N=5), M²GRPO(N=5), MAPPO(N=5), (가능하면 NRPO no-KL).
**절차:**
1. seed 0~9(또는 0~4) 학습. seed 인자 이미 존재(train_*.py).
2. mean, std, **95% bootstrap CI**(reduction·drift) 보고.
3. **validation/test seed 분리:** eval은 9000~9004 고정(현재), 별도 test seed set(예: 8000~8004)으로 best.pt 재평가하는 최종 test 단계 추가.
4. paired test(예: NRPO+KL vs M²GRPO Wilcoxon)는 저널판에서만.

**성공/완료 기준:** robustness claim을 mean±CI로 방어. "observed across 3 seeds" → "consistent across N seeds with bootstrap CI".

### (2) 현재 구현으로 실행 가능 여부 → **가능**

- `--seed` 인자 존재(train_nrpo.py:341 등), `--run_id`로 묶기 가능. seed 5~10 추가 학습은 인자만으로 가능.
- **추가 필요:** bootstrap CI·paired test 집계 스크립트(코드에 없음), test-seed 재평가 루틴.

### (3) 구현 계획

1. **재학습:** 대표 조건 ×(seed 3→10). 코드 변경 0.
2. **`scripts/stats_report.py`**(신규): JSON 다수 입력 → mean/std/bootstrap CI(scipy 또는 numpy resample), 선택적 Wilcoxon/Mann-Whitney. 작업량 S.
3. **test-seed 재평가(선택):** `scripts/eval_checkpoint.py`(신규): best.pt 로드 → 새 seed set으로 `run_eval`. NRPO/M²GRPO/MAPPO의 `load`+`get_deterministic_actions` 재사용. 작업량 S~M.
4. **smoke test:** stats 스크립트에 기존 3 seed 넣어 mean이 CLAUDE.md 72.2%와 일치하는지.
5. **작업량 S(스크립트) + 재학습 ~10~20 GPU-h.**
6. **선행:** A1·A2 protocol 확정(어느 조건을 확장할지).

---

## A8. Task/환경 일반화 실험

**분류: 저널 확장용**

### (1) 상세 실험 절차·방법

**목적:** 단일 V-formation 의존 비판 완화 — 새 formation·disturbance에서 NRPO+KL 경향 유지 확인.

**확장 1 — Formation 형태:** line, circle, moving formation(리더가 이동 궤적 따라감).
**확장 2 — Disturbance:** observation noise(obs에 Gaussian), communication delay(이웃 obs 지연), packet loss(이웃 obs 일부 drop), obstacle(충돌 영역).

**설정:** 최소 1개 새 task에서 **NRPO+KL vs 가장 강한 baseline(M²GRPO)** 만 먼저 (전 알고리즘 부담되면). N=5, 3 seed, 동일 budget.
**지표:** formation error reduction(task별 적절한 목표 오차 재정의), drift. 경향(NRPO+KL ≥ baseline)이 유지되는지.

**성공/완료 기준:** ≥1개 새 task에서 NRPO+KL 우위 경향 유지.

### (2) 현재 구현으로 실행 가능 여부 → **불가능 (구현 필요)**

코드 근거:
- `_build_formation_offsets`(v_formation_env.py:41-53)는 **V-formation 고정 offset만** 생성(pair k: x=−k, y=±0.7k). line/circle/moving 없음.
- `_compute_rewards`(L268-298)·`reset`(L98-117)에 noise/delay/packet-loss/obstacle 로직 전무. obs는 깨끗(L248-266).
- moving formation: 리더 reward가 mean follower error(L280)라 정지형. 이동 궤적 개념 없음.

### (3) 구현 계획

1. **Formation 추상화:** `VFormationEnv`에 `formation_type ∈ {v, line, circle}` 인자 + `_build_formation_offsets`를 type별 분기(line: y=0,x=−k; circle: 원주 등각 배치). moving: 리더 목표가 시간함수 `leader_goal(t)`. 작업량 M.
2. **Disturbance 래퍼** `src/envs/disturbance_wrapper.py`(신규, env 비침습):
   - obs noise: `obs += N(0,σ)`.
   - delay: 이웃 obs 블록을 d-step 버퍼에서.
   - packet loss: 확률 p로 이웃 블록을 0/마지막값.
   - obstacle: 위치 추가 + 충돌 페널티.
   - 인터페이스: `DisturbanceWrapper(env, obs_noise=0, delay=0, drop_p=0, obstacles=[])` reset/step 위임. 작업량 M~L.
3. **train 스크립트:** `--formation_type`, `--obs_noise` 등 인자 추가. obs_dim 불변이면 actor 재사용(노이즈/지연/드롭은 dim 불변; obstacle obs 추가 시 dim 변동 주의).
4. **smoke test:** 각 formation_type로 env reset/step이 정상 shape 반환, random rollout이 NaN 없이 도는지. 래퍼 적용 시 obs_dim 일치 확인.
5. **작업량 L** (env 분기 + 래퍼 + 재학습). **권장: line formation 1종 + obs noise 1종만 먼저** (최소 일반화 근거).
6. **선행:** A1 protocol(동일 budget·eval).

---

## 권장 실행 순서

PI 방향(`00_director_direction.md`: 우선순위 1 = best/final footing 통일, 재실행 불요부터)과 의존성을 반영한 순서.

### Phase α — 재학습 0, 즉시 (국내 학회 토대)
1. **A2** Best/Final/Drift 재집계 — `scripts/aggregate_results.py` 작성. **가장 먼저.** 모든 후속 표의 토대, 재학습 불요.
2. **A4(1차)** KL ablation drift 재집계 — A2 스크립트 재사용, β=0/0.01/0.1 drift 표.

### Phase β — 소규모 로깅 패치 + 재학습 (국내 학회 핵심)
3. **A3** Signal Degradation 로깅 패치(adv_std·grad_norm·log_std·nbr_sigma) → N=5 β=0 vs 0.1 재실행. `fig_sd` 보강.
4. **A4(완전판)** A3 로깅으로 β=0/0.01/0.1 재실행, entropy/log_std 변화량까지.

### Phase γ — 중규모 재학습 (국내 학회 공정성 마무리)
5. **A1** 동일 1M·동일 checkpoint 비교(MAPPO n_episodes=10000 재학습 + best.pt + step축 정렬). **국내 학회 제출의 마지막 관문.**

### Phase δ — 저널 확장 (제출 후/상향 투고)
6. **A7** seed 5~10 + bootstrap CI (저비용·고효과, 먼저).
7. **A6** step vs return-to-go 2×2 (mechanism claim).
8. **A5** N_a 고정 degree/topology (H3 강화, 그래프 5종 중 ring·knn 우선).
9. **A8** task/noise 일반화 (line + obs-noise 최소판 먼저).

### 가장 먼저 착수할 3개
- **A2** (재집계, 즉시, 토대) → **A3** (로깅 패치, Signal Degradation 핵심) → **A1** (동일조건 비교, 공정성 최대 공격점 제거).
