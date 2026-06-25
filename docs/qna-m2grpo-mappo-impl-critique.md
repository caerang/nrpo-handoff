# QnA + 비평: M²GRPO / MAPPO 구현 해부와 롤아웃·하이퍼파라미터 비판

> **목적**: 현재 코드베이스의 `m2grpo.py`·`mappo.py`·`train_mappo.py`·`parallel_envs.py`가
> *무엇을 어떻게* 구현했는지 정리하고, 특히 **MAPPO 롤아웃과 하이퍼파라미터를 심층 비평**한다.
> **1차 출처**: 코드(`src/...`), `docs/quick_review/m2grpo-paper-deep-dive.md` (arXiv:2604.19404).
> **대상 독자**: ML 재학습자 (직관 → 근거 → 비판).
> **표기**: 🔴 중대 / 🟡 보통 / 🟢 경미.

---

## 0. 한 장 요약

| 알고리즘 | 한 줄 정체 | 핵심 파일 |
|---------|-----------|----------|
| **MAPPO** | centralized critic + GAE(step-level) — "critic 있는 상한선" baseline | `mappo.py`, `train_mappo.py` |
| **M²GRPO (구현)** | 논문의 *MAGRPO 학습 규칙*만 떼어낸 critic-free 버전 (Mamba 제외, MLP) | `m2grpo.py`, `parallel_envs.py` |

**가장 중요한 비평 3개 (먼저 읽기):**
1. 🔴 **배치 비대칭** — MAPPO는 *1 에피소드(=100 transition)마다 업데이트*, M²GRPO는 *G=10 에피소드(=1000 transition)마다 업데이트*. "MAPPO가 빨리 수렴"은 알고리즘 우위인지 **업데이트 빈도 차이**인지 혼재.
2. 🔴 **비교 공정성** — MAPPO는 50k steps(500 ep)에서만 보고되고 M²GRPO/NRPO는 1000k steps. MAPPO의 **수렴 상한이 측정되지 않음**.
3. 🔴 **죽은 파라미터** — `value_coeff=0.5`는 actor/critic 분리 업데이트 구조라 **실제로 쓰이지 않음**(설정-구현 불일치).

---

## Part A. 무엇을, 어떻게 구현했나 (요약)

### A.1 M²GRPO (구현) — `src/algorithms/m2grpo.py`

세 단계:

1. **에피소드 return** `compute_episode_returns` (m2grpo.py:30): $R^i_j = \sum_t \gamma^t r^i_{j,t}$, $\gamma=0.99$.
2. **그룹 어드밴티지** `compute_magrpo_advantages` (m2grpo.py:44) = 논문 식 (5):
   $$A^i_j = \frac{R^i_j - \bar{R}^i}{\text{Std}_i(R)+\epsilon}, \quad \epsilon=10^{-8}$$
   `mean/std`를 **axis=0 (G개 환경 축)** 으로 — "자기 자신의 평행우주끼리 z-score". (axis=1로 바꾸면 NRPO)
3. **PPO-clip** `M2GRPO.update` (m2grpo.py:126) = 논문 식 (6): episode-level adv `[G,N]`을 `[G,T,N]`로 broadcast(:142) → 한 에피소드 모든 step이 동일 부호 신호. critic·KL 없음(논문 식 6과 일치).

> 정책망은 **MLP `SharedActor`** (mappo.py에서 재사용). 논문의 Mamba2+BiMamba2+MHA는 **의도적으로 제외** — 세 알고리즘의 네트워크를 고정해 *어드밴티지 정의*만 비교하기 위함(controlled comparison).

### A.2 MAPPO — `src/algorithms/mappo.py`

- **Actor** `SharedActor` (:25): MLP(64, 2-layer, Tanh), 직교 초기화, 상태독립 `log_std`(초기 −0.5 → σ≈0.61, clamp[−3,0.5]).
- **Critic** `CentralizedCritic` (:76): 전체 에이전트 관측 concat($\text{obs\_dim}\times N$) → 스칼라 1개.
- **GAE** `compute_gae` (:178): $\delta^i_t = r^i_t + \gamma V(s_{t+1}) - V(s_t)$, $A^i_t = \text{GAE}(\delta^i)$. **공유 $V$ + per-agent 보상** → step-level dense.
- **update** (:210): per-agent adv 정규화(:238) → **critic MSE 단독 루프**($n\_critic\_epochs$) → **actor PPO-clip 단독 루프**($n\_epochs$). 옵티마이저 분리, critic lr = actor lr × 3(:137).

---

## Part B. MAPPO 롤아웃 심층 + 비평 — `train_mappo.py` `collect_episode`

### B.1 롤아웃이 실제로 하는 일 (collect_episode, :41)

```
한 에피소드(최대 T=100 step) 수집:
  매 step: obs_rms로 정규화 → get_actions(샘플+value) → env.step
           raw_obs / norm_obs / action / log_prob / reward / value / done 저장
끝나면: 마지막 obs로 bootstrap next_value 계산
훈련 루프(:257): collect_episode 1회 → obs_rms.update → compute_gae → update  (에피소드마다 1 업데이트)
```

세부적으로 잘 된 점부터:
- 🟢 **raw obs / 정규화 obs 분리 저장**(:95–96): `obs_rms`는 raw로 갱신, 학습은 정규화 obs로 — 정석.
- 🟢 **bootstrap value**(:92): truncation(max_steps)에서 next_value를 0으로 죽이지 않고 추정값 사용 — VFormationEnv는 진짜 terminal이 없으므로 올바른 처리.
- 🟢 **raw-action log_prob**(SharedActor.sample, mappo.py:57, "Fix 4"): clamp 전 action으로 log_prob 계산 → 경계(±1)에서 importance ratio 편향 방지. 정석.
- 🟢 **deterministic eval 분리**(run_eval, :110): stochastic 학습곡선은 entropy에 오염되므로 mean-action eval로 순수 정책 품질 측정 — 방법론적으로 좋음.

### B.2 비평

**🔴 B-1. 업데이트당 배치가 100 transition (1 에피소드)뿐**
- PPO 표준 배치는 보통 2048~8192 step. 여기선 **1 에피소드(T=100) → 즉시 1 업데이트**. shared actor 기준 100×N 샘플.
- 결과: **gradient 분산이 큼**, PPO clip의 trust-region 가정이 약해짐. 작은 배치에 `n_epochs=4`를 돌리면 per-batch overfitting 위험.
- 더 중요한 건 **M²GRPO와의 비대칭**: M²GRPO는 G=10 에피소드를 모아 1 업데이트(parallel_envs.py:56–98) → 업데이트당 배치가 **10배**. 즉 같은 env-step에서 **MAPPO가 10배 더 자주** 업데이트한다.
- → "MAPPO가 50k step에서 74.7%로 빠르게 수렴"이라는 관찰이 **(a) centralized critic의 dense signal 덕인지, (b) 단지 업데이트를 10배 자주 해서인지** 분리되지 않는다.

**🟡 B-2. 미니배치·셔플 없음**
- 에피소드 전체를 단일 배치로 `n_epochs`만큼 반복(mappo.py:260). step 간 강한 시계열 상관 → SGD 가정 약화. 최소한 minibatch 셔플이 있어야 표준적.

**🟢 B-3. `compute_gae`가 `dones`를 받지만 쓰지 않음**
- `compute_gae(... dones)`(mappo.py:178)에 `dones`가 인자로 들어오나 루프에서 **사용 안 됨**. VFormationEnv가 truncation-only라 결과적으로는 맞지만, "왜 무시하는가"가 코드에 드러나지 않는 **죽은 인자**. 진짜 terminal이 생기면 조용히 버그가 됨.

**🟡 B-4. 액션 샘플링이 에이전트별 파이썬 루프**
- `get_actions`가 `for i in range(N)`로 1개씩 forward(mappo.py:150). `[N,D]`를 한 번에 통과시킬 수 있는데 안 함 → 롤아웃 wall-clock 손해(정확성 문제는 아님). M²GRPO `parallel_envs`는 G·N **이중 루프**라 더 느림.

---

## Part C. 하이퍼파라미터 심층 + 비평 (train_mappo.py:219–233, argparse:363–382)

### C.1 값 표와 평가

| 파라미터 | 값 | 평가 |
|----------|-----|------|
| `gamma` | 0.99 | 🟢 표준 |
| `gae_lambda` | 0.95 | 🟢 표준 |
| `clip_eps` | 0.2 | 🟢 표준 |
| `lr` (actor) | **3e-4** | 🟡 논문 MAPPO baseline은 1e-3 (deep-dive §5.2). "후반 불안정 방지"로 낮춤 — 합리적이나 *논문 재현은 아님* |
| critic lr | **9e-4** (=lr×3, mappo.py:137) | 🟡 critic이 비정상 타깃 추적하도록 ↑ — 타당하나 아래 C-2와 결합 시 과적합 |
| `n_epochs` (actor) | **4** | 🟡 논문 baseline K=20. "drift 감소"로 낮춤 — 작은 배치엔 맞는 선택이나 역시 *논문값과 다름* |
| `n_critic_epochs` | **30** | 🟡 C-2 참조 |
| `value_coeff` | 0.5 | 🔴 **사용 안 됨** (C-3) |
| `entropy_coeff` | 0.0 | 🟡 탐색이 `log_std`에만 의존 (C-4) |
| `max_grad_norm` | 0.5 | 🟢 표준 |
| `reward_scale` | 0.1 | 🟡 critic NaN 방지 매직넘버 (C-5) |
| `log_std` 초기 | −0.5 (σ≈0.61) | 🟢 탐색 노이즈 축소 의도, 합리적 |

### C.2 🟡 critic 30 epoch을 100-step 단일 에피소드에

- `n_critic_epochs=30`(:376)을 **단 1개 에피소드(100 step)** 의 return 타깃에 반복 fit(mappo.py:247). 작은 배치 + 많은 epoch = **이 에피소드의 return에 과적합** → value가 trajectory-specific해져 다음 에피소드에서 baseline 편향.
- B-1(작은 배치)과 상호작용해 악화됨. "critic을 빨리 따라잡게 한다"는 의도는 맞지만, 더 큰 롤아웃 배치 + 적은 epoch이 더 안전하다.

### C.3 🔴 `value_coeff`는 죽은 파라미터

- 표준 PPO는 `loss = actor_loss + value_coeff·critic_loss`로 **합쳐서** 역전파. 그런데 이 구현은 actor/critic을 **분리된 옵티마이저·루프**로 업데이트(mappo.py:247–256 critic 단독, :260–290 actor 단독)하며 `critic_loss`에 **`value_coeff`를 곱하지 않는다**.
- 즉 `value_coeff=0.5`는 생성자에 저장(:126)만 되고 **어디서도 쓰이지 않음**. 설정-구현 불일치 → 누군가 이 값을 튜닝해도 아무 효과 없음. 제거하거나 주석으로 "분리 업데이트라 미사용" 명시 필요.

### C.4 🟡 entropy_coeff=0 → 탐색이 log_std에만 의존

- entropy 보너스가 0이라 탐색은 학습 가능한 `log_std`(초기 σ≈0.61)에만 의존. 정책이 날카로워지면 σ가 줄고 **조기 수렴(premature convergence)** 위험. formation엔 통했지만(정밀 제어라 정당), 이건 "운 좋게 맞은" 영역이지 일반 원칙은 아님.

### C.5 🟡 reward_scale=0.1은 critic 스케일링 band-aid

- 주석(:235): reward_scale 없으면 critic loss ≈16000 → NaN. 즉 0.1은 **value 타깃 크기를 줄이려는 손튜닝 상수**. 원리적 대안은 **return/value normalization (PopArt)** 또는 advantage만 정규화하고 value는 표준화. 현재 방식은 reward 규모가 바뀌면 다시 손봐야 하는 취약점.

### C.6 🟡 centralized value가 이질적 에이전트를 구분 못 함

- critic 타깃 = **에이전트별 return의 평균** `ret.mean(dim=-1)`(mappo.py:242). 그리고 GAE는 이 **공유 $V$** 를 모든 에이전트의 $\delta^i$에 사용(:199). critic 입력에 **agent-id/one-hot이 없어** 리더와 팔로워를 구분 불가.
- 그런데 보상은 이질적임: 리더 보상 = $-\,$(팔로워 평균오차)$+$전진, 팔로워 = $-\,$자기오차(env `_compute_rewards`, v_formation_env.py:282–296). → **공유 baseline이 이질적 에이전트에 구조적 편향**을 준다. per-agent adv 정규화(:238)는 *스케일*만 맞추고 *부호/구조*는 못 고침.
- 더 원리적: critic 입력에 agent index 추가하거나 per-agent value head. 현재는 가장 단순한 형태.

---

## Part D. 비교 공정성 비평 (가장 중요)

**🔴 D-1. MAPPO는 50k steps에서만 보고됨 → 수렴 상한 부재**
- `train_mappo.py`의 `n_episodes` 기본 500(:366) × T=100 = **50k env-steps**. 반면 M²GRPO/NRPO는 1000 ep × G=10 × 100 = **1000k env-steps**. (`CLAUDE.md`도 "MAPPO 64.2% final, 50k steps만"으로 명시.)
- 따라서 "최종 성능 순위"에서 MAPPO 숫자는 **20배 적은 예산**의 값이다. 이는 MAPPO를 *과소평가*가 아니라 오히려 *유리*하게 보이게 한다(샘플 효율 측면). 하지만 **MAPPO를 1000k까지 돌린 수렴 상한이 없어** apples-to-apples "최종 성능" 비교가 불가능하다.
- **권고**: MAPPO도 동일 env-step(1000k)까지 학습해 (a) 50k 시점(샘플 효율), (b) 1000k 시점(수렴 상한) 두 지점을 모두 보고해야 공정.

**🔴 D-2. 업데이트 빈도 혼재 (B-1 재진술, 비교 관점)**
- 같은 env-step에서 MAPPO는 업데이트 10배. "MAPPO가 빠르다"가 critic/GAE 덕인지 업데이트 빈도 덕인지 분리 안 됨. 최소한 (i) MAPPO도 G개 에피소드 모아 업데이트하거나, (ii) M²GRPO도 1 에피소드마다 업데이트하는 통제 조건이 있어야 깔끔.

**🟡 D-3. lr·epoch가 논문 baseline과 다름**
- 우리 MAPPO: lr 3e-4, actor epoch 4. 논문 MAPPO baseline: lr 1e-3, K 20(deep-dive §5.2). 우리 환경에 맞춘 튜닝이라 *불공정하진 않지만*, "논문 MAPPO를 그대로 재현한 baseline"이라고 말하면 안 된다. **우리 환경에서 재튜닝한 MAPPO**라고 표기해야 정확.

---

## Part E. 종합 평가

### E.1 강점 (공정하게)
- critic-free(M²GRPO)와 centralized-critic(MAPPO)을 **동일 MLP actor로 고정**해 비교 — 네트워크 교란 제거(논문 자체의 "Mamba 효과 혼재" 약점을 우리는 회피). ✅
- raw/정규화 obs 분리, bootstrap value, raw-action log_prob, log_ratio clamp, per-agent adv 정규화, deterministic eval 분리 — **수치 안정성·방법론 디테일이 견고**. ✅
- 코드가 단순·가독성 높고 NaN 가드가 촘촘. ✅

### E.2 우선순위별 개선 제안

| 우선 | 항목 | 처방 |
|:---:|------|------|
| 🔴 | MAPPO 수렴 상한 부재 (D-1) | MAPPO를 1000k까지 학습, 50k·1000k 두 지점 보고 |
| 🔴 | 업데이트 빈도 혼재 (D-2/B-1) | MAPPO도 G개 에피소드 모아 업데이트(배치 통일) |
| 🔴 | `value_coeff` 죽은 파라미터 (C-3) | 제거 또는 "분리 업데이트라 미사용" 주석 |
| 🟡 | critic 과적합 위험 (C-2) | 배치↑ 후 critic epoch↓, 또는 value clipping |
| 🟡 | reward_scale 매직넘버 (C-5) | return/value normalization(PopArt)로 대체 |
| 🟡 | 공유 baseline 편향 (C-6) | critic 입력에 agent-id 추가 |
| 🟢 | `dones` 죽은 인자 (B-3) | 사용하거나 시그니처에서 제거 + 주석 |
| 🟢 | 롤아웃 per-agent 루프 (B-4) | `[N,D]` 배치 forward로 속도 개선 |

### E.3 결론
현재 구현은 **연구 비교용으로는 충분히 정확하고 안정적**이며, 특히 "네트워크 고정 + 어드밴티지만 변경"이라는 통제는 NRPO vs M²GRPO 비교의 핵심 강점이다. 다만 **MAPPO baseline은 (a) 50k에서만 보고, (b) 업데이트 빈도가 10배, (c) 논문값과 다른 lr/epoch** 라는 세 가지 때문에 *"converged-performance reference"가 아니라 "sample-efficiency reference"* 로만 해석해야 한다. 논문에 MAPPO를 "강한 최종 baseline"으로 내세우려면 D-1/D-2를 반드시 보완해야 한다.

---

## 다음 단계 / 더 읽을 것

- `docs/qna-grpo-group-advantage.md` — GRPO 그룹 어드밴티지와 NRPO 재정의의 직관.
- `docs/quick_review/m2grpo-paper-deep-dive.md` §4.4 — 논문 하이퍼파라미터 표(미명세 항목 "본문 확인 필요" 마커 보존).
- `src/algorithms/mappo.py:210` `update` — value_coeff 미사용 확인 지점.
- `src/utils/parallel_envs.py:56` — M²GRPO의 G개 순차 롤아웃(업데이트 배치 = G×T).
- **검증 실험 제안**: MAPPO를 `--n_episodes 1000`으로 1000k까지 돌려 수렴 상한 확보 → 3-way 최종 비교를 동일 env-step에서 재작성.
