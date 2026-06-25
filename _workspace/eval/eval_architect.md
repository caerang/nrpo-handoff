# 실험 설계·결과 분석 평가 (Architect)

> 평가자: experiment-architect
> 평가일: 2026-06-11
> 대상: NRPO — GRPO를 군집 비행 제어에 적용 (swarm-grpo)
> 근거 자료: CLAUDE.md, experiment-report-phase2-3.md, phase-4-experiments-log.md, comparison-3way-mappo-m2grpo-nrpo.md, experiment-status-and-expectations.md, h3-spectral-topology-experiment-plan.md, option-a-n7-experiment-plan.md, how-to-run-experiments.md, paper-draft.md, src/algorithms/nrpo.py, src/envs/v_formation_env.py

---

## 종합 판정 (실험의 엄밀성)

이 연구는 **디버깅 이력·하이퍼파라미터·재현 명령이 매우 성실하게 기록**된 점, 그리고 부정 결과(N=3 FAIL, Signal Degradation 발산)를 은폐하지 않고 정직하게 적은 점에서 엔지니어링 위생은 평균 이상이다. 그러나 **핵심 주장("NRPO+KL 72.2% > M²GRPO 67.8% > MAPPO 64.2%")을 떠받치는 비교가 과학적으로 공정하지 않다.** 결정적 결함 세 가지가 결합되어 있다: (1) **비대칭 평가 기준** — NRPO만 `best eval`, baseline은 `final eval`로 보고하여 cherry-picking 구조가 메인 표에 박혀 있다(같은 best 기준이면 M²GRPO≈74~80%로 NRPO를 앞섬). (2) **비대칭 샘플 예산** — MAPPO는 50k steps, NRPO/M²GRPO는 1,000k steps인데도 같은 표에서 "감소율"을 직접 비교한다(20배 예산 차이). (3) **통계적 무근거** — seed 3개, 표준편차·검정 전무, n=3에서 4.4%p 차이를 "surpass"로 서술한다. 게다가 환경 코드(`_compute_rewards`)에서 리더 보상 = −평균 팔로워 오차로 설계되어 NRPO의 이웃 비교 분모/분자에 **구조적 교란**이 들어가 있다. 가설 H2·H3는 미검증이고, ablation은 KL 하나를 제외하면 사실상 없다. **현 상태로는 어떤 학회/저널 리뷰어도 main result 표의 공정성을 즉시 문제 삼는다.** 정직성은 높으나 비교 설계가 결론을 지지하지 못한다.

**5점 척도: 2.0 / 5.0** (기록·정직성 +, 비교 공정성·통계·ablation·가설 커버리지 모두 게재 미달)

---

## 1. 가설↔실험 매핑

**현재 상태**
- 가설은 세 개(`experiment-status-and-expectations.md` §4, `phase-4-experiments-log.md` §3.4): H1(이웃 baseline이 self-baseline보다 sample efficient), H2(step-level이 long-horizon에서 유리), H3(Fiedler value ∝ 학습 속도).
- 매핑 현황:
  - **H1**: 3-way 비교(MAPPO/M²GRPO/NRPO) N=3·N=5로 검증 시도 → "KL 조건부 성립"으로 판정. 실험 존재함.
  - **H2**: T=50/100/200 비교가 **전혀 수행되지 않음**. paper-draft §6에도 "검증 필요"로만 남음. 매핑 누락.
  - **H3**: Fiedler value 실험 미수행. 두 개의 상세 계획서(option-a-n7, h3-spectral-topology)는 있으나 **실행 0건**. 매핑 누락.

**결함·부족**
- 3개 가설 중 **2개(H2, H3)가 데이터로 전혀 검증되지 않음** — 가설 1개→실험 1세트 원칙 위반. 논문 draft는 이 미검증 가설들을 contribution narrative에 끌어다 쓰고 있다(예: §6.5 "N 증가 ∝ 안정성"을 H3로 포장하려는 흔적).
- H1 자체가 도중에 정의가 바뀌었다. 원래 H1은 "sample efficient"(동일 env_steps에서 빠른 수렴)인데, 50k·100k·500k 모든 시점에서 NRPO가 M²GRPO·MAPPO에 **패배**(comparison-3way §3.2~3.5). 즉 **H1은 sample-efficiency 정의로는 기각**이다. 그런데 보고서는 평가 기준을 "1,000k에서의 best eval 최종 성능"으로 슬쩍 옮겨 "조건부 성립"으로 재서술했다. 이는 가설 이동(moving the goalpost)이다.
- H3의 핵심 교란(full graph에서 λ₂는 N의 재라벨)은 `option-a-n7` §2.2에서 스스로 정확히 지적했음 — 설계 인식은 훌륭하나 정작 실행이 없어 가설은 공중에 떠 있다.

**보강 제안**
1. **H1을 정직하게 재정의·재판정**: "sample efficiency"를 주장하려면 동일 env_steps 학습곡선(x=env_steps)에서 AUC 또는 "50% 도달 step 수"로 비교해야 한다. 현재 데이터로는 H1은 **기각**이며, 살릴 주장은 "충분한 예산에서 best peak 성능"뿐이다 — 이건 sample efficiency가 아니라 asymptotic performance다. 가설 문구를 바꾸고 strategist에 통보.
2. **H2 최소 실험**: T∈{50,100,200} × 3 seed로 NRPO vs M²GRPO. 가장 적은 추가 비용으로 가설 하나를 살린다.
3. **H3는 h3-spectral-topology 계획(Tier B: C8(1,2) vs C8(1,3), degree 고정)을 실행하기 전에는 paper에서 언급 금지.** 미검증 가설을 contribution으로 쓰지 말 것.

---

## 2. Baseline 공정성

**현재 상태**
- Baseline은 MAPPO(centralized critic, 강함)와 M²GRPO(직접 경쟁 방법). 강한 baseline 선택 자체는 적절. SharedActor를 세 방법이 공유해 backbone 변수는 통제됨(좋음).
- 비교는 N=3, N=5 두 규모에서 수행.

**결함·부족 (리뷰어가 즉시 잡는 지점)**
- **비대칭 env_steps**: MAPPO=50k, M²GRPO=NRPO=1,000k. CLAUDE.md·phase-4 §1.5 최종표·paper §5.2가 이 셋의 "감소율"을 **같은 표 같은 칸에서 직접 비교**한다. MAPPO에 1,000k를 주면 어떻게 되는지에 대한 데이터가 없다 — MAPPO는 50k에서 이미 64.2%이므로 1,000k에서 더 높을 개연성이 크고, 그러면 "NRPO 최고" 주장이 무너진다. paper §6.4가 "MAPPO N/A at 1000k"로 칸을 비워둔 것은 **공백을 유리하게 활용**한 것.
- **lr_decay 비대칭**: NRPO만 일부 설정에서 lr_decay로 ep500 이후 학습이 멈춘 반면(phase-4 §2.2 "이유 3"), M²GRPO는 lr 유지. 저자 스스로 NRPO N=5 패배 원인 중 하나로 lr_decay를 들었다 — 즉 baseline과 제안기법의 **lr 스케줄이 통제되지 않았다.** 대표 결과(KL=0.1)는 lr_decay=1.0이라 다행이나, 비교표 안에 lr_decay=0.1 NRPO 행이 섞여 있어 일관성 훼손.
- **하이퍼파라미터 탐색 비대칭**: NRPO는 N=3에서 6회, N=5에서 KL 3수준 등 광범위 sweep 후 best config를 골랐다. MAPPO·M²GRPO에 동일한 탐색 예산을 줬다는 증거가 없다(Phase 2/3 보고서 보면 MAPPO도 디버깅은 많았으나 KL·adv_clip 같은 추가 축 탐색은 NRPO 전용). **제안기법만 튜닝하고 baseline은 고정**이면 비교가 제안기법에 유리하게 기운다.
- **Independent PPO 누락**: 설계 문서(CLAUDE.md §6, experiment-status §4)가 lower-bound baseline으로 명시한 Independent PPO가 끝내 실행되지 않았다.

**보강 제안**
1. **동일 env_steps에서 전 방법 비교**를 메인으로 승격: MAPPO를 1,000k(또는 NRPO를 50k가 아닌 wall-clock·step 통일)로 맞춰 재실행. 최소한 "MAPPO @ 1000k" 한 셀은 반드시 채운다. 이게 없으면 "NRPO가 최고"는 성립 불가.
2. **lr 스케줄·탐색 예산을 baseline에도 동일 적용** — M²GRPO에도 KL/탐색을 주거나, NRPO도 무탐색 default로 한 번 보고하여 탐색 이득을 분리.
3. Independent PPO를 lower bound로 추가(저비용, 0.5일).

---

## 3. 통계적 엄밀성 (seed·분산·best/final·cherry-picking)

**현재 상태**
- Seed 3개(0,1,2) 전 실험 공통. 모든 seed를 표에 보고(개별 seed 비공개 없음) — 이 점은 정직.
- 결정론적 eval(50ep마다, 고정 eval seed 9000+i, 5 episodes)로 stochastic 오염 회피 — 좋은 관행.

**결함·부족 (치명적)**
- **best eval vs final eval 혼용 = 구조적 cherry-picking.** comparison-3way §1 표에 명시: NRPO는 `best eval`, MAPPO·M²GRPO는 `final eval`. 메인 결론표(paper §5.2 N=5)에서 NRPO=72.2%(best)를 M²GRPO=67.8%(final)와 나란히 놓는다. 그러나:
  - M²GRPO Seed 0 best는 ep250 0.120m(80%), Seed 1 best ep950 0.171m(~72%), Seed 2 best ep700 0.192m(68%) → **M²GRPO best avg ≈ 73~74%**로 NRPO best 72.2%를 **앞선다**(Phase 3 학습곡선·comparison 부록 수치로 산출 가능).
  - 즉 **같은 기준(best)으로 맞추면 NRPO의 우위는 사라진다.** 현재 우위는 NRPO만 peak, baseline만 끝점을 보고한 데서 나온 인공물.
- **분산·표준편차·유의성 검정 전무.** seed 3개로 평균만 보고. NRPO+KL(77.8/75.1/63.8)의 표준편차는 약 ±7%p, M²GRPO(75.3/80.9/47.1)는 약 ±18%p로 **신뢰구간이 완전히 겹친다.** 4.4%p 차이는 n=3에서 통계적으로 무의미. 그럼에도 paper는 "surpassing by 4.4 percentage points"로 단정.
- **seed 3개는 RL 분산 추정에 부족** — 스킬 가이드 권장(5+, 가능하면 10). 저자 스스로 Phase 2-3 보고서 §5.4에서 "3 seeds는 variance 추정에 부족, 10 seeds 확장"을 약속했으나 미이행.
- N=3 Seed 1은 6회 모두 FAIL인데 이를 "구조적 한계"로 서술 — 정직하나, 동시에 N=3에서 best를 골라온 다른 seed와의 보고 기준 불일치를 드러낸다.

**보강 제안**
1. **평가 기준을 단일화**: 모든 방법을 **final eval(또는 마지막 K eval의 평균)**로 통일. best eval을 쓰려면 모든 방법에 동일 적용. best-final gap은 별도 "안정성" 지표로 분리 보고. 이 한 가지만 고쳐도 main 표가 정직해진다.
2. **seed ≥ 5(이상적 8~10)**, 평균±표준편차 + Welch t-test 또는 Mann-Whitney U 보고. 4.4%p가 살아남는지 검정.
3. 학습곡선은 seed 분산 음영 밴드와 함께. peak 보고 시 "어느 ep에서" + final도 동시 명기.

---

## 4. Ablation 충실성

**현재 상태**
- **KL coefficient ablation(0.0/0.01/0.1)**은 잘 설계됨 — 임계값(0.01→0.1 도약) 발견은 유의미. analytical vs sample-based KL의 log_std gradient 차이를 코드(`nrpo.py` kl_std 항)·수식으로 뒷받침 — 알고리즘 기여로서 단단함.
- N(3/5) 변화에 따른 안정성도 일부 ablation 성격.

**결함·부족**
- **이웃 정의(neighborhood) ablation 부재.** NRPO의 핵심 novelty는 "공간 이웃" 그룹인데, full graph **단 하나만** 구현됨(`make_neighbor_graph`는 'full' 외 전부 raise). role-based/ring/kNN 비교가 없어 **"이웃 비교가 효과의 원인인가"를 분리하지 못한다.** 이게 가장 큰 ablation 공백 — 제안기법의 정체성을 검증하는 ablation이 없음.
- **N과 이웃 수가 교란**되어 분리 안 됨. N=3→5에서 좋아진 게 이웃 수(std 안정) 때문인지 task 난이도·obs_dim 때문인지 구분 불가. 저자가 h3-spectral 계획서에서 이 교란을 정확히 식별(C8(1,2) vs C8(1,3) degree 고정)했으나 미실행.
- **adv_clip ablation 부재.** adv_clip=5.0이 Signal Degradation 폭발을 막는 핵심 장치인데(코드 주석), clip 유무/값(5 vs 10 vs off) 비교가 hyperparameter sweep에 단편적으로만 있고 통제된 ablation이 아니다.
- **KL ablation이 N=5에서만**, N=3에서는 KL=0.1 한 점만(Option B). KL의 인과를 N과 분리한 2D 표(N × KL)가 빈칸 다수.

**보강 제안**
1. **이웃 그래프 ablation을 최우선 추가**: 고정 N에서 full vs role-based vs ring(또는 self-only=M²GRPO 근사). NRPO의 정체성을 검증하는 필수 ablation. h3-spectral 계획서의 코드 확장(make_neighbor_graph)을 먼저 구현.
2. **degree 고정 λ₂ 분리**(C8(1,2) vs C8(1,3), Tier B): 이웃 수 효과 vs 연결성 효과 인과 분리. 어떤 결과든 과학적 진술이 나옴(계획서 §7).
3. adv_clip on/off/값 ablation을 KL과 직교하게 1세트.

---

## 5. 결과 분석 심층성

**현재 상태**
- **Signal Degradation 발견은 이 연구의 진짜 자산.** "좋은 정책 → 이웃 보상 std→0 → advantage=noise → drift"는 메커니즘이 명확하고, 수식 조건(λ₃=0에서 동일 보상)·코드(adv_clip 필요성 주석)·경험적 증거(N=3 발산, best-final gap)가 일관되게 연결된다. analytical KL의 restoring force(e^{2δ}−1)로 이어지는 논리도 설득력 있다.
- N=3 구조적 한계 해석(이웃 2명 → std 표본 2개 → 붕괴 빈번)은 직관적으로 타당.

**결함·부족**
- **Signal Degradation의 직접 측정이 없다.** 핵심 주장은 "σ^N(i)→0"인데, 정작 **학습 중 σ^N(i)의 추이를 로깅·플롯한 데이터가 자료에 없다**(option-a 계획서 §5.2에 "이웃 reward std 추이"를 측정 지표로 적었으나 실행 데이터는 미기재). 발산·best-final gap은 **간접 증거**일 뿐. 메커니즘을 직접 보이는 σ 곡선이 없으면 리뷰어는 "정말 std 붕괴가 원인인가, 아니면 단순 과적합/lr 문제인가"를 의심한다.
- **N=3 구조적 한계 해석에 환경 교란이 빠져 있다.** 코드(`_compute_rewards`)상 리더 보상 = −mean(팔로워 오차)이다. 즉 NRPO가 full graph에서 리더를 팔로워의 이웃으로 비교할 때, 리더 보상이 팔로워들의 평균과 기계적으로 얽혀 있어 z-score 분자·분모가 왜곡된다. 보고서는 "리더-팔로워 보상 이질성"으로 언급은 하나, 이게 **환경 설계가 만든 인공 교란**(reward shaping 선택)이지 NRPO 알고리즘의 본질적 한계가 아닐 수 있다는 점을 구분하지 못한다. Seed 1이 6회 모두 발산하는 게 알고리즘 탓인지 이 reward 결합 탓인지 분리 안 됨.
- **N=5에서 NRPO(noKL)가 N=3보다 더 나빠지는(54.1%→44.7%)** 현상은 "이웃 수↑면 안정"이라는 메인 narrative와 모순되는데, 이 모순을 "task 난이도↑/lr_decay" 등으로 사후 설명만 하고 통제 실험으로 분리하지 않음. narrative의 약한 고리.
- "왜 formation control이 episode-level(M²GRPO)에 유리한가"(phase-4 §2.2)와 "왜 step-level(NRPO)이 우월한가"(paper §6.3)가 **상호 모순적 서술**로 공존. 같은 데이터로 양쪽 주장을 다 하고 있어 분석의 일관성이 흔들린다.

**보강 제안**
1. **σ^N(i) 추이를 직접 로깅·플롯**하여 Signal Degradation을 일차 증거로 승격. best 도달 전후로 σ가 실제로 붕괴하는지, KL이 이를 막는지 곡선으로 제시. (메커니즘 논문의 핵심)
2. **리더 reward 결합을 통제**: 리더를 이웃 그래프에서 제외하거나, 리더 보상을 팔로워 평균과 분리한 reward로 재실험 → Seed 1 발산이 알고리즘 탓인지 reward 결합 탓인지 분리.
3. N=3→5→7 단조성 모순을 정면 분석(task 난이도 정규화한 지표로 재비교).

---

## 6. 재현성

**현재 상태 (이 항목은 강점)**
- 하이퍼파라미터가 알고리즘별로 표로 완비(Phase 2/3 보고서, phase-4 부록, paper §5.1, how-to-run §전체 인수표).
- Run ID 타임스탬프 체계, seed별 폴더, experiment.md/experiment_results.json 자동 생성, best/final.pt 저장 구조 명확.
- 시드 고정 정책 명시: torch/numpy seed, env seed = args.seed (M²GRPO는 seed*100+j), eval seed=9000+i.
- 컨테이너(pytorch:2.4.0-cuda12.4-cudnn9-devel), GPU(RTX 6000 Ada), wall-clock 기록.
- **결정론적 재현 검증**: Option B 재실행(`2026-06-10_15-10-22`)이 `2026-05-27_19-22-48`와 숫자 완전 일치 — 재현성 실증. 우수.

**결함·부족**
- requirements.txt에 **정확한 버전 핀(pettingzoo/gymnasium 등)** 이 자료에 미기재 — 라이브러리 버전 드리프트 위험.
- `results/` 인벤토리에 run_id 없는 leftover(seed_0/1/2)가 남아 "분석 대상 아님"으로 표기되어 있으나, 정리되지 않은 결과 디렉토리는 재현 혼선 요인.
- N=5 초기 formation error가 표마다 0.844~0.871(phase-4) vs N=3 0.607 — 초기 조건 분포가 N에 따라 달라 "감소율"의 baseline이 일정하지 않다(절대 오차 비교 시 주의 필요). 재현은 되나 지표 해석의 비교가능성 문제.

**보강 제안**
1. requirements 정확 버전 핀 + `pip freeze` 스냅샷을 각 run에 저장.
2. leftover 결과 디렉토리 제거/아카이브.
3. eval 절대 오차와 상대 감소율을 함께 보고(초기 오차가 N마다 다르므로 감소율만으론 오인 소지).

---

## 7. 타당성 위협 (threats to validity)

**현재 상태**
- 자료 곳곳에 한계 언급은 있음(paper §8 Limitations: 초기 sample efficiency 열위, best-final gap, N=3 불안정). 정직성 점수는 줄 만하다.

**결함·부족 — 일반화를 위협하는 미처리 요소**
- **단일 자체제작 환경(VFormationEnv)**: PettingZoo 등 표준 벤치마크 0건. 모든 결론이 한 toy 환경(10m×10m, T=100, 연속 force)에 종속. M²GRPO 원논문은 pursuit-evasion인데 여기선 formation으로 task도 바뀌어 "M²GRPO 약점"이 task 전이 탓일 가능성 미배제.
- **소규모 N(≤5 실측, 7+ 미실행)**: "swarm"을 표방하나 실측 최대 N=5. 군집 일반화 주장 근거 약함.
- **짧은 학습·작은 네트워크**: MLP hidden=64 2-layer, 1000ep. 스케일 일반화 미확인.
- **리더 reward shaping의 인위성**(§5 참조): formation error 정의가 NRPO 비교를 교란하는데 이를 "환경 특수성" 위협으로 명시 안 함.
- **lambda_forward=0**: 전진 보상을 끈 채 학습 → 실제 "비행/전진 군집"과 괴리. paper의 reward 식에 λ₃가 있으나 전 실험 0으로 고정. Signal Degradation 조건(§4.2)이 정확히 λ₃=0에 의존 → **λ₃>0이면 결론이 달라질 수 있음**을 검증 안 함.
- **외부 타당성 검정 전무**: OOD/노이즈/실기 전이 실험 0(experiment-status §4가 best case로 OOD 우위를 약속했으나 미이행).

**보강 제안**
1. **λ₃>0 실험**: Signal Degradation이 λ₃=0 가정에 결정적으로 의존하므로, λ₃>0에서 σ 붕괴가 완화되는지 확인 — 결론의 robustness 또는 한계를 명확히.
2. **표준 벤치마크 1개 이상**(예: MPE simple_spread/formation, PettingZoo) 추가로 환경 특수성 위협 완화.
3. Limitations에 "단일 환경·소 N·리더 reward 결합·λ₃=0 의존"을 명시적 threats로 기재.

---

## 게재 전 반드시 보강할 실험·분석 Top 5

1. **평가 기준 통일 + 통계 검정 (최우선, 비용 최저).** 모든 방법을 final eval(또는 last-K 평균)로 재집계하고, seed ≥5(이상 8~10)로 확장, 평균±std + Welch t-test/Mann-Whitney 보고. best eval은 모든 방법에 동일 적용하거나 "안정성" 보조지표로 분리. → 현재 "NRPO 최고" 주장이 살아남는지 정직하게 판정. (이것이 안 되면 메인 결론 철회 필요)

2. **동일 env_steps에서 MAPPO 1,000k 셀 채우기.** MAPPO에 NRPO와 같은 1,000k를 주고 비교. paper §6.4의 "N/A" 공백 제거. 이 데이터 없이는 "NRPO > MAPPO"는 비대칭 예산 인공물.

3. **이웃 그래프 ablation (NRPO 정체성 검증).** make_neighbor_graph를 ring/role/full로 확장(h3-spectral 계획의 코드 작업) 후 고정 N에서 비교 + degree 고정 λ₂ 분리(C8(1,2) vs C8(1,3), Wilcoxon). "이웃 비교가 효과 원인인가"와 H3를 동시에 falsifiable하게 시험.

4. **σ^N(i) 직접 로깅으로 Signal Degradation 일차 증거화.** 학습 중 이웃 reward std 곡선을 plot하여 (a) best 도달 후 σ 붕괴, (b) KL이 σ 유지, (c) N↑로 σ 덜 붕괴를 직접 제시. 현재는 전부 간접 증거.

5. **리더 reward 결합 통제 + λ₃>0 robustness.** 리더를 이웃 그래프에서 분리(또는 reward 재설계)하여 N=3 Seed 1 발산이 알고리즘 vs 환경 교란 중 무엇인지 분리. 동시에 λ₃>0에서 Signal Degradation·결론이 유지되는지 검증(현재 결론은 λ₃=0에 구조적으로 의존).

---

## 핵심 결론 요약

1. **정직성·재현성은 강점이나 비교 공정성이 결론을 지지하지 못한다** — 종합 2.0/5.0, 현 상태로는 게재 불가.
2. **메인 표가 구조적 cherry-picking**: NRPO만 best eval, baseline은 final eval. 같은 best 기준으로 맞추면 M²GRPO(≈73~74%)가 NRPO(72.2%)를 앞서 핵심 우위가 소멸한다.
3. **비대칭 샘플 예산**: MAPPO 50k vs NRPO/M²GRPO 1,000k(20배)를 같은 칸에서 비교. "MAPPO @1000k" 데이터가 비어 있어 "NRPO 최고"는 미검증.
4. **통계 부재**: seed 3개, 표준편차·검정 없음. 4.4%p 차이는 n=3·겹치는 분산에서 무의미한데 "surpass"로 단정.
5. **가설 3개 중 H2·H3 미검증**, H1은 sample-efficiency 정의로는 사실상 기각(전 시점에서 NRPO 패배) — 평가 기준을 best peak로 옮겨 "조건부 성립"으로 재서술한 goalpost 이동.
6. **Ablation 빈약**: KL 외에 이웃 정의(NRPO 정체성)·degree·adv_clip 통제 ablation 없음. full graph만 구현됨.
7. **Signal Degradation은 진짜 기여**이나 핵심 변수 σ^N(i)의 직접 측정이 없어 간접 증거에 의존. 환경의 리더 reward 결합·λ₃=0 가정이 결론을 교란/제약하는데 통제되지 않음.
8. 살릴 길: 평가 기준 통일+seed 확대+MAPPO 1000k+이웃 ablation+σ 로깅이면 "asymptotic 성능 + 메커니즘(Signal Degradation/KL)" narrative로 workshop~RA-L 수준 재포지셔닝 가능. "sample efficiency·SOTA" 주장은 현 데이터로 철회 권장.
