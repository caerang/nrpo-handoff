# NRPO 논문 보완 작업 계획: 추가 실험 필요 항목 vs 원고 보강 항목

작성일: 2026-06-17

기준 문서: `docs/paper-revision-plan-from-chatgpt-share.md`

## 목적

이 문서는 NRPO 논문 보완 계획을 두 갈래로 재정리한다.

1. **추가 실험 후 보완해야 하는 항목**: 새 결과가 없으면 원고에서 강하게 주장하기 어렵거나, 현재 데이터만으로는 confound를 분리할 수 없는 작업.
2. **단순 표현 수정 또는 논리 보강으로 즉시 처리 가능한 항목**: 현재 실험 결과와 구현을 바꾸지 않고도 원고의 정확성, 방어 가능성, 완성도를 높일 수 있는 작업.

국내 학회 제출을 우선 목표로 하되, 저널 확장용 실험은 별도 단계로 분리한다.

## 핵심 판단

현재 가장 먼저 해야 할 일은 **원고 보강 항목을 먼저 처리하는 것**이다. 이유는 비교 공정성, Laplacian 주장, Signal Degradation 설명, reward/loss 수식 정합성은 새 실험이 없어도 심사자가 즉시 지적할 수 있는 문제이기 때문이다.

추가 실험은 두 단계로 나눈다. 국내 학회 제출용으로는 동일 기준 재정리, best/final 동시 보고, KL ablation 정리, Signal Degradation 보조 지표 정도가 충분하다. 고정 agent 수에서 topology degree만 바꾸는 실험, 5~10 seed 확장, return-to-go ablation은 저널 확장 단계로 둔다.

## A. 추가 실험 후 보완해야 하는 항목

### A1. 동일 조건 알고리즘 비교

분류: 국내 학회 제출 전 강력 권장

현재 문제:

- MAPPO는 50k env steps, M²GRPO/NRPO는 1,000k env steps로 학습되어 직접 성능 우열 비교가 불공정하다.
- NRPO는 best checkpoint, MAPPO/M²GRPO는 final checkpoint 중심으로 보고되어 checkpoint 기준도 다르다.

필요 작업:

- N=5 조건에서 다음 알고리즘을 동일 protocol로 정리한다.
  - MAPPO
  - M²GRPO
  - NRPO without KL
  - NRPO+KL
- 가능하면 동일 조건으로 재학습한다.
  - env steps: 1M
  - seeds: 최소 3개
  - evaluation interval: 동일
  - evaluation seeds: 동일
  - checkpoint reporting: best, final, last-window mean 모두 기록
- 재학습이 어렵다면 기존 결과로 비교 범위를 제한한다.
  - MAPPO 50k는 sample efficiency 결과로만 제시
  - NRPO/M²GRPO 1M은 long-horizon performance 결과로 분리

원고 반영:

- 결과 표를 `Initial`, `Best`, `Final`, `Last-window mean`, `Best-to-final drift`, `Success seeds` 구조로 재작성한다.
- 결론 문장은 직접 우열 대신 다음처럼 제한한다.
  - "MAPPO showed faster early convergence under the 50k-step budget, whereas NRPO+KL achieved higher peak performance in the longer 1M-step setting."

완료 기준:

- NRPO만 유리한 checkpoint 기준으로 비교되는 표와 문장이 사라진다.

### A2. Best/Final/Drift 동시 보고

분류: 국내 학회 제출 전 권장

현재 문제:

- NRPO에는 best-to-final drift가 존재하므로 best만 보고하면 불안정성을 숨기는 것처럼 보일 수 있다.

필요 작업:

- 기존 로그에서 각 run의 다음 값을 추출한다.
  - initial formation error
  - best eval error
  - final eval error
  - best episode
  - final reduction
  - best reduction
  - drift gap: `final error - best error` 또는 `best reduction - final reduction`
- 알고리즘별 평균과 표준편차를 계산한다.

원고 반영:

- "PASS 50%"는 주 지표가 아니라 보조 지표로 이동한다.
- main text는 formation error와 reduction 평균을 중심으로 쓴다.
- drift는 Signal Degradation 및 KL regularization의 동기와 연결한다.

완료 기준:

- 성능 개선과 불안정성이 동시에 보인다.

### A3. Signal Degradation 보조 지표 추가

분류: 국내 학회 제출 전 강력 권장

현재 문제:

- 현재 Signal Degradation은 neighbor reward std와 formation error 중심으로 설명되어 있다.
- "std가 작아지면 noise가 된다"는 주장을 설득하려면 advantage 또는 update 변동성 지표가 있으면 좋다.

필요 작업:

- 기존 학습 로그 또는 체크포인트 rollout에서 가능한 지표를 확인한다.
  - neighbor reward std
  - advantage std 또는 advantage variance
  - gradient norm
  - policy entropy 또는 log-std
  - evaluation formation error
- 새 로그가 없다면 가장 비용 낮은 방식으로 추가 logging을 구현한다.
  - NRPO update 시 batch별 advantage mean/std 저장
  - policy entropy/log_std 저장
  - 가능하면 gradient norm 저장
- 대표 조건은 N=5, NRPO no-KL vs NRPO+KL로 둔다.

원고 반영:

- Figure `fig_sd`를 "reward std collapse + advantage/update variance + formation error drift" 구조로 보강한다.
- Signal Degradation 문장은 noise amplification으로 정리한다.

완료 기준:

- reward std 감소와 policy drift 사이에 advantage variance 또는 update instability 근거가 추가된다.

### A4. KL Ablation 재정리

분류: 국내 학회 제출 전 권장

현재 문제:

- KL=0, 0.01, 0.1 결과는 있으나 best 중심으로 해석되면 drift 완화 효과가 충분히 드러나지 않을 수 있다.

필요 작업:

- β=0, 0.01, 0.1에 대해 다음 값을 같은 표로 정리한다.
  - best reduction
  - final reduction
  - drift gap
  - success seeds
  - entropy/log_std 변화량이 있으면 포함
- 가능하면 seed별 curve를 함께 확인한다.

원고 반영:

- KL의 효과를 "최고 성능 향상"보다 "drift 완화 및 update 안정화"로 설명한다.
- KL=0.1이 단순 tuned hyperparameter가 아니라 Signal Degradation 완화 목적이라는 논리를 강화한다.

완료 기준:

- KL regularization의 역할이 peak score가 아니라 안정성 보강으로 제시된다.

### A5. Agent Count와 Neighbor Degree 분리 실험

분류: 저널 확장용

현재 문제:

- N=3,5,7 실험은 전체 agent 수, degree, 관측 차원, formation geometry, task difficulty가 동시에 변한다.
- 이 결과만으로 "이웃 수 증가 효과"를 주장하기 어렵다.

필요 작업:

- 전체 agent 수를 고정한다. 예: `N_a=10`.
- neighbor degree만 바꾼다. 예: `k in {2,4,6,9}`.
- graph 종류를 확장한다.
  - k-nearest-neighbor
  - ring
  - random graph
  - radius graph
  - dynamic graph
- 각 조건에서 best/final/drift/Signal Degradation onset을 비교한다.
- 가능하면 algebraic connectivity 또는 Fiedler value와 성능 안정성의 상관을 계산한다.

원고 반영:

- 저널 버전에서 H3를 "agent count observation"에서 "topology degree effect"로 강화한다.

완료 기준:

- 이웃 수 효과를 agent 수 confound 없이 주장할 수 있다.

### A6. Step Reward vs Return-to-Go 2x2 Ablation

분류: 저널 확장용

현재 문제:

- NRPO의 성능 향상이 spatial neighbor grouping 때문인지 instantaneous step reward 때문인지 분리되지 않는다.

필요 작업:

| 비교 그룹 | Step reward | Episode/return-to-go |
|---|---|---|
| Parallel environments | 신규 구현/실험 | 기존 M²GRPO |
| Spatial neighbors | 현재 NRPO | 신규 구현/실험 |

- spatial neighbor + return-to-go advantage를 구현한다.
- parallel env + step reward baseline을 구현한다.
- 동일 N=5, 동일 budget에서 비교한다.

원고 반영:

- NRPO의 기여를 "spatial neighbor grouping"과 "step-level credit"으로 분해한다.

완료 기준:

- 성능 향상의 원인 귀속이 가능해진다.

### A7. Seed 및 통계 확장

분류: 저널 확장용

현재 문제:

- 3 seed 결과만으로 robustness 또는 statistical significance를 주장하기 어렵다.

필요 작업:

- 주요 조건을 5 seed 이상, 가능하면 10 seed로 확장한다.
- mean, std, 95% bootstrap confidence interval을 보고한다.
- paired test는 저널 버전에서만 사용한다.
- validation seed와 final test seed를 분리한다.

원고 반영:

- "observed across three seeds"에서 "statistically supported" 수준으로 claim을 올릴 수 있다.

완료 기준:

- robustness claim을 통계적으로 방어할 수 있다.

### A8. Task/환경 일반화 실험

분류: 저널 확장용

현재 문제:

- 현재 결과는 단일 2D V-formation 환경에 의존한다.

필요 작업:

- formation 형태 추가:
  - line
  - circle
  - moving formation
- disturbance 추가:
  - observation noise
  - communication delay
  - packet loss
  - obstacle
- 주요 알고리즘 전체를 다 돌리기 어렵다면 NRPO+KL과 가장 강한 baseline만 먼저 비교한다.

원고 반영:

- "custom V-formation에 특화된 update"라는 비판을 줄인다.

완료 기준:

- 최소 1개 이상의 새로운 task에서 NRPO+KL의 경향이 유지된다.

## B. 단순 표현 수정 또는 논리 보강으로 즉시 처리 가능한 항목

### B1. Laplacian 주장 축소

분류: 즉시 수정

현재 문제:

- "NRPO가 consensus dynamics와 수학적으로 동일하다"는 식의 표현은 과하다.

작업 계획:

- Abstract, Introduction, Method, Conclusion에서 다음 표현을 찾는다.
  - mathematically equivalent to consensus dynamics
  - equivalent to graph Laplacian consensus
  - proves stability
  - consensus dynamics와 동일
- 모두 numerator 한정 표현으로 바꾼다.
  - "The numerator of the neighbor-relative advantage has the same random-walk Laplacian form as a local consensus residual."
- advantage 전체, policy gradient update, formation convergence로 확장하는 문장은 삭제하거나 limitations로 이동한다.

필요 산출물:

- `docs/paper-en/main.tex` 표현 수정
- `docs/paper-ko/main.tex` 표현 수정

완료 기준:

- Laplacian 주장이 "수학적 구조 유사성"으로 제한된다.

### B2. Signal Degradation 논리 재서술

분류: 즉시 수정

현재 문제:

- `sigma -> 0`이면 자동으로 noise가 된다는 설명은 논리적으로 취약하다.

작업 계획:

- Signal Degradation 정의를 다음 구조로 바꾼다.
  - reward gap과 reward std가 함께 작아짐
  - 작은 fluctuation이 denominator로 정규화되며 상대적으로 증폭됨
  - 그 결과 advantage/update variance가 커질 수 있음
  - KL regularization은 이 시기의 policy drift를 제한함
- 간단한 noise model을 추가한다.
  - `r_i = \bar{r} + eta_i`
  - `A_i = (eta_i - mean_N eta) / (std_N eta + epsilon)`
- "noise가 된다" 대신 "noise-sensitive", "variance-amplifying", "can amplify small fluctuations"를 사용한다.

필요 산출물:

- Signal Degradation subsection 문단 교체
- Figure caption에서 "proof"보다 "empirical evidence" 표현 사용

완료 기준:

- reviewer가 "reward가 같으면 advantage가 0 아닌가?"라고 물었을 때 본문이 이미 답을 준다.

### B3. Reward Equation 정합성 수정

분류: 즉시 수정, 구현 확인 필요

현재 문제:

- 본문 reward 식과 Signal Degradation 분석에서 사용하는 reward 항이 다르다.

작업 계획:

- 구현 파일에서 실제 reward 구성을 확인한다.
- follower reward와 leader reward를 분리해 쓴다.
- forward velocity term이 실제 구현에 있다면 `lambda_3 v_x`를 reward equation에 포함한다.
- 실제 구현에 없다면 Signal Degradation 분석과 본문에서 해당 항을 삭제한다.
- 모든 lambda 값을 실험 설정 표에 넣는다.

필요 산출물:

- Method reward equation 수정
- Experimental setup hyperparameter table 수정

완료 기준:

- reward 식, 구현 설명, 실험 설정이 서로 맞는다.

### B4. PPO/KL Loss 부호 정리

분류: 즉시 수정, 구현 확인 필요

현재 문제:

- 전체 목적함수가 maximize objective인지 minimize loss인지 불명확하다.

작업 계획:

- 구현에서 optimizer가 최소화하는 loss를 확인한다.
- 본문 식을 최소화 loss로 통일하는 편이 안전하다.
  - `L_total(theta) = -L_clip(theta) + beta D_KL(pi_theta || pi_ref)`
- 만약 논문에서 objective를 최대화로 정의한다면 KL 항은 `- beta D_KL`로 쓴다.
- PPO clipping term의 부호도 같은 convention에 맞춘다.

필요 산출물:

- Algorithm 또는 Method의 objective equation 수정
- Equation caption에 "minimized loss" 또는 "maximized objective" 명시

완료 기준:

- KL 항이 regularization으로 작동한다는 점이 식에서 명확하다.

### B5. 기호 체계 정리

분류: 즉시 수정

현재 문제:

- `N`이 agent 수와 neighbor 수로 혼용될 수 있다.

작업 계획:

- notation table 또는 method 초반에 기호를 고정한다.
  - `N_a`: number of agents
  - `\mathcal{N}(i)`: neighbor set of agent i
  - `d_i = |\mathcal{N}(i)|`: neighbor degree
  - `G`: number of parallel environments
  - `T`: episode horizon
- 본문 전체에서 agent 수와 neighbor degree를 분리해 치환한다.

필요 산출물:

- Notation paragraph/table 추가
- 모든 `N` 사용처 점검

완료 기준:

- N=3,5,7 결과와 neighbor size 논의가 혼동되지 않는다.

### B6. M²GRPO 설명 재검증 및 보수적 표현

분류: 즉시 수정, 문헌 확인 필요

현재 문제:

- M²GRPO group definition을 잘못 쓰면 novelty가 흔들린다.

작업 계획:

- `docs/quick_review/m2grpo-paper-deep-dive.md`와 원 논문/코드 기준으로 group definition을 확인한다.
- 확실하지 않은 부분은 단정하지 않는다.
- Table 1에서는 "our implemented M²GRPO baseline"과 "original M²GRPO"의 범위를 구분한다.
- "M²GRPO를 능가" 대신 "in our V-formation benchmark" 또는 "under our implementation and evaluation setting"을 붙인다.

필요 산출물:

- Related Work 문단 수정
- Baseline 설명 수정
- Table 1 caption 수정

완료 기준:

- NRPO novelty가 baseline 오해에 의존하지 않는다.

### B7. N=3,5,7 해석 수정

분류: 즉시 수정

현재 문제:

- 현재 결과를 "neighborhood-size scan"으로 부르면 confound가 크다.

작업 계획:

- 제목과 표/그림 caption 수정
  - "Neighborhood-size scan" -> "Agent-count and effective-neighborhood comparison"
- 결론을 다음처럼 제한한다.
  - "N=5 and N=7 configurations showed more consistent pass behavior than N=3 in the tested complete-graph settings."
- 원인 귀속은 limitations에 명시한다.
  - agent count, degree, observation dimension, geometry difficulty가 함께 변했다.

필요 산출물:

- Results subsection 제목 수정
- Figure/table caption 수정
- Limitations 문단 추가

완료 기준:

- reviewer가 confound를 지적해도 본문이 이미 인정하고 있다.

### B8. Robustness/통계 표현 낮추기

분류: 즉시 수정

현재 문제:

- 3 seed만으로 statistical robustness, structural robustness를 주장하기 어렵다.

작업 계획:

- 금지 표현을 검색 후 교체한다.
  - statistically robust
  - structural robustness
  - universally stable
  - proves stability
  - guarantees
- 권장 표현으로 바꾼다.
  - observed across three seeds
  - consistent in the tested seeds
  - suggests improved stability
  - empirically mitigates drift
- 통계 검정이 없다면 p-value나 significant 표현을 쓰지 않는다.

필요 산출물:

- Abstract/Conclusion/Results claim strength 수정

완료 기준:

- 현재 데이터 수준과 claim strength가 맞는다.

### B9. PASS 50% 기준의 위치 조정

분류: 즉시 수정

현재 문제:

- 50% PASS 기준은 임의적 threshold처럼 보일 수 있다.

작업 계획:

- PASS를 주 성능 지표가 아닌 보조 지표로 설명한다.
- 주 지표는 다음 순서로 둔다.
  - absolute formation error
  - reduction percentage
  - mean/std
  - best/final/drift
  - success seeds
- PASS threshold의 목적을 "readability-oriented success count"로 낮춘다.

필요 산출물:

- Results table caption 수정
- Metric definition 문단 수정

완료 기준:

- PASS 수가 논문의 핵심 결론처럼 보이지 않는다.

### B10. Related Work 및 참고문헌 보강

분류: 즉시 수정 가능, 일부 문헌 조사 필요

현재 문제:

- 참고문헌 12편은 journal 기준으로 부족하고, 국내 학회에서도 관련 연구 폭이 좁아 보일 수 있다.

작업 계획:

- 다음 카테고리별로 문헌을 보강한다.
  - multi-agent credit assignment
  - graph-based MARL
  - decentralized formation control
  - reward/advantage normalization
  - policy KL regularization
  - MAPPO/PPO critic-free MARL
  - M²GRPO 및 GRPO 원 논문
- 국내 학회 제출용은 18~22편 정도를 목표로 한다.
- 검증되지 않은 논문 내용은 단정하지 않는다.

필요 산출물:

- `references.bib` 보강
- Related Work 2~3문단 보강

완료 기준:

- NRPO가 어떤 선행 흐름 사이의 gap을 메우는지 명확해진다.

### B11. 원고 형식 정리

분류: 즉시 수정

현재 문제:

- summary page, placeholder, 깨진 문자, reference 문제는 완성도에 직접 영향을 준다.

작업 계획:

- 학회 양식에서 요구하지 않는 "SUMMARY OF THIS PAPER"는 삭제 또는 대폭 축소한다.
- 저자/소속 placeholder를 정리한다.
- 깨진 하이픈, section/table/figure reference, undefined citation을 확인한다.
- 삭제한 공간은 Method, Experiment Protocol, Limitations에 재배치한다.

필요 산출물:

- EN/KO main.tex 정리
- PDF 재컴파일

완료 기준:

- 형식적 미완성 인상이 사라진다.

## C. 추천 작업 순서

### Phase 1. 즉시 원고 보강

목표: 새 실험 없이 reject risk를 낮춘다.

작업:

1. Laplacian claim 축소
2. Signal Degradation 논리 재서술
3. reward/loss/notation/leader reward 정합성 수정
4. M²GRPO 설명 보수화
5. N=3,5,7 해석 수정
6. robustness/PASS 표현 낮추기
7. summary/placeholder/reference 정리

산출물:

- 수정된 `docs/paper-en/main.tex`
- 수정된 `docs/paper-ko/main.tex`
- 재컴파일된 PDF

성공 기준:

- 새 실험이 없어도 "과장된 주장"과 "수식 불일치" 지적을 상당 부분 방어할 수 있다.

### Phase 2. 기존 결과 재분석 및 표/그림 재작성

목표: 이미 있는 데이터에서 최대한 공정한 reporting을 만든다.

작업:

1. 각 알고리즘의 best/final/initial/drift 추출
2. 평균과 표준편차 계산
3. PASS를 보조 지표로 이동
4. `fig_sd`, `fig_curves`, `fig_nsize` caption과 해석 수정
5. 가능한 경우 advantage variance/log_std/entropy 지표 추가

산출물:

- result summary CSV 또는 Markdown table
- 수정된 paper figures
- 수정된 Results section

성공 기준:

- NRPO의 장점과 drift limitation이 함께 보인다.

### Phase 3. 국내 학회용 최소 추가 실험

목표: 비교 공정성에 대한 가장 큰 공격 지점을 줄인다.

우선순위:

1. N=5 동일 조건 비교 또는 기존 비교의 해석 제한
2. KL ablation best/final/drift 재정리
3. Signal Degradation 보조 지표 logging

산출물:

- 국내 학회 제출용 clean result package
- limitations가 포함된 최종 원고

성공 기준:

- "왜 NRPO만 best인가?", "왜 MAPPO는 50k인가?" 질문에 답할 수 있다.

### Phase 4. 저널 확장 실험

목표: 상향 투고용 novelty와 일반화 근거를 강화한다.

작업:

1. 5~10 seed 확장
2. fixed `N_a`, varying degree topology 실험
3. step reward vs return-to-go 2x2 ablation
4. task/noise/delay 일반화
5. Signal Degradation variance derivation

산출물:

- 저널 확장판 Results/Appendix
- 더 강한 H3 및 mechanism claim

성공 기준:

- Robotics and Autonomous Systems, JIRS, IEEE Access 수준에서 비교 공정성과 일반화 비판을 방어할 수 있다.

## D. 실행 판단표

| 항목 | 실험 필요 여부 | 국내 학회 전 필요도 | 먼저 할 일 |
|---|---:|---:|---|
| Laplacian claim 축소 | 아니오 | 필수 | 본문 표현 수정 |
| Signal Degradation 논리 재서술 | 아니오 | 필수 | noise amplification 문단 추가 |
| reward/loss/notation 정합성 | 아니오 | 필수 | 구현 확인 후 식 수정 |
| M²GRPO 정의 보수화 | 아니오 | 필수 | 원문/코드 확인 후 baseline 설명 수정 |
| N=3,5,7 해석 수정 | 아니오 | 필수 | caption/title/limitations 수정 |
| robustness/PASS 표현 낮추기 | 아니오 | 필수 | Results/Conclusion 문장 수정 |
| best/final/drift 동시 보고 | 부분적 | 강력 권장 | 기존 로그 재분석 |
| 동일 조건 알고리즘 비교 | 예 | 강력 권장 | N=5 protocol 확정 |
| Signal Degradation 보조 지표 | 부분적/예 | 강력 권장 | 로그 가능 지표 확인 |
| KL ablation 재정리 | 부분적 | 권장 | 기존 run에서 best/final/drift 추출 |
| fixed agent count topology | 예 | 저널용 | N_a 고정 실험 설계 |
| step reward vs return-to-go | 예 | 저널용 | 2x2 ablation 구현 |
| 5~10 seed 통계 | 예 | 저널용 | 대표 조건 seed 확장 |
| task/noise/delay 일반화 | 예 | 저널용 | 추가 env 설계 |

## E. 당장 착수할 세부 To-do

### 원고 보강 To-do

- [ ] `main.tex`에서 Laplacian/consensus 관련 강한 표현을 검색한다.
- [ ] Laplacian 동치 주장을 advantage numerator에 한정한다.
- [ ] Signal Degradation subsection을 noise amplification 중심으로 다시 쓴다.
- [ ] reward equation과 실제 구현 reward term을 대조한다.
- [ ] KL objective/loss 부호를 구현 기준으로 정리한다.
- [ ] `N_a`, `d_i`, `G`, `T` notation을 도입한다.
- [ ] M²GRPO baseline 설명을 원문/코드 기준으로 재검증한다.
- [ ] N=3,5,7 subsection 제목과 해석을 agent-count observation으로 수정한다.
- [ ] robustness, proves, equivalent, guarantee 류 표현을 낮춘다.
- [ ] PASS 50% 기준을 보조 지표로 내린다.
- [ ] summary page와 placeholder를 정리한다.

### 실험/분석 To-do

- [ ] 기존 결과에서 알고리즘별 best/final/initial/drift 값을 추출한다.
- [ ] result table에 mean/std를 추가한다.
- [ ] KL ablation 결과를 best/final/drift 기준으로 재정리한다.
- [ ] Signal Degradation용 advantage std/log_std/entropy/gradient norm 로그가 있는지 확인한다.
- [ ] 없으면 최소 logging patch를 설계한다.
- [ ] 동일 조건 N=5 비교를 재실험할지, 기존 결과를 제한적으로 해석할지 결정한다.
- [ ] 저널 확장용 fixed `N_a`, varying degree 실험은 별도 계획서로 분리한다.

