---
name: paper-workshop
description: 고품질 학술 논문을 처음부터 끝까지 작성하는 연구팀 오케스트레이터. 주제 탐구→선행 조사→갭 분석→가설 수립→실험 설계→집필→심층 리뷰→개정의 전 과정을 7인 에이전트 팀(연구 책임자 PI 포함)으로 조율하며, 전체 연구 방향 검토·디렉팅(우선순위·go/no-go)도 담당한다. "논문 쓰자", "논문 작성", "연구 시작", "논문 워크숍", "주제부터 논문까지", "paper writing", "연구 방향 검토", "어느 실험 먼저", "우선순위", "go/no-go", "지금 논문화 가능한가" 요청 시 사용한다. 또한 "다시 실행", "재실행", "업데이트", "수정", "보완", "이전 결과 기반으로", "리뷰 반영해서 개정", "갭만 다시", "실험 계획만", "결과 정리만", "특정 섹션만 다시" 같은 후속/부분 재실행 요청에도 반드시 사용한다. 강화학습/비행제어 도메인에 최적화되어 있다.
---

# 논문 워크숍 (Paper Workshop) — 오케스트레이터

연구 아이디어에서 출판 가능한 논문까지, 7인 전문가 팀을 조율한다. **실행 모드: 에이전트 팀** (파이프라인 + 생성-검증 루프, 전략 체크포인트마다 PI의 방향 검토, `_workspace/` 파일 기반 핸드오프).

## 팀 구성

| 에이전트 | 역할 | 스킬 |
|----------|------|------|
| research-director | 전체 방향 검토·디렉팅·go/no-go (PI, 전략 두뇌) | research-direction |
| research-strategist | 주제·갭·RQ·가설 | paper-topic-research |
| literature-surveyor | 선행 조사·Related Work 근거 | literature-survey (+analyze-paper) |
| experiment-architect | 실험 설계·결과 정리 | experiment-design |
| experiment-engineer | 실험 코드 구현·실행 (general-purpose) | experiment-implementation |
| academic-writer | 집필(한국어→영어) | academic-writing |
| critical-reviewer | 심층 리뷰·개선 도출 | paper-deep-review |

`experiment-engineer`는 코드 작성·실행이 필요하므로 Agent 호출 시 `subagent_type: "general-purpose"`로 지정한다(나머지는 기본).

모든 Agent 호출은 `model: "opus"`를 명시한다.

## Phase 0: 컨텍스트 확인 (반드시 먼저)

`_workspace/` 존재 여부로 실행 모드를 판별한다:

- **미존재** → **초기 실행** (Phase 1부터 전체)
- **존재 + 부분 수정 요청**("갭만 다시", "리뷰 반영") → **부분 재실행** (해당 에이전트만 재호출, 의존 산출물은 읽기만)
- **존재 + 새 입력/새 주제** → **새 실행** (기존 `_workspace/`를 `_workspace_prev/`로 이동 후 초기 실행)
- **방향 검토·디렉팅만** 요청("어느 실험 먼저", "지금 논문화 가능한가", "이게 새 논문인가", "우선순위") → 파이프라인 전체를 돌리지 않고 **research-director만 단독 호출**(전체 상태 진단 → `00_director_direction.md`). 디렉티브에 따라 후속 Phase를 선택 실행.

부분 재실행 시 의존 그래프를 따져 영향받는 다운스트림만 갱신한다 (예: 가설 변경 → 실험 설계·집필·리뷰 영향).

## 데이터 흐름 (파일 기반 + 메시지)

```
_workspace/
  00_director_direction.md     (방향 검토·디렉티브·go/no-go)  ← 전략 체크포인트마다 갱신
  01_strategist_topic.md       (주제)
  02_surveyor_litreview.md     (선행 조사)
  03_strategist_gap.md         (갭 분석)
  04_strategist_hypothesis.md  (RQ·가설)
  05_architect_expplan.md      (실험 계획)
  05b_engineer_manifest.md     (실험 코드 구현 매니페스트·실행법)
  06_architect_results.md      (결과 정리)   ← engineer 실행 결과 또는 사용자 raw 결과
  07_writer_draft_ko.md        (한국어 초안)
  08_reviewer_review.md        (리뷰·개선)
  09_writer_final_en.md        (영어 최종)
```
- 중간 산출물은 `_workspace/`에 보존(감사 추적). 최종본만 사용자 지정 경로에 추가 출력.
- 실시간 조율은 SendMessage, 작업 상태는 TaskCreate/TaskUpdate.

## 워크플로우

### Phase 1: 팀 구성 + 주제·선행조사 (협업)
1. `TeamCreate`로 7인 팀 구성(연구 책임자 PI 포함), `TaskCreate`로 과업·의존성 등록.
2. **research-strategist** → 주제 탐구(`01`). 탐색 키워드 산출.
3. **literature-surveyor** → 키워드 기반 멀티앵글 선행 조사(`02`). 핵심 논문 심층 분석.
   - strategist와 surveyor는 SendMessage로 조사 범위를 조율(전략가가 "이 영역 더 파달라" 요청 가능).
4. 체크포인트: 주제·조사를 사용자에게 요약 보고, 방향 확인.

### Phase 2: 갭 분석 + 가설 수립
5. **research-strategist** → `02` 기반 갭 분석(`03`), RQ·가설 수립(`04`).
5.5. **research-director** → 갭·가설이 *가장 강한 앵글*인지 방향 검토(`00`). novelty 포지셔닝(부품 교체 vs 새 주장)·우선순위 확인. 약하면 strategist에 재설정 디렉팅.
6. 체크포인트: 갭·RQ·가설 + PI 방향 검토를 사용자에게 보고, 승인 후 진행 (연구 방향이 여기서 확정).

### Phase 3: 실험 설계
7. **experiment-architect** → 가설(`04`) 기반 실험 계획(`05`). 가설↔실험 1:1 매핑.
8. critical-reviewer에게 실험 설계 공정성 사전 점검 요청(선택). 약한 baseline/누락 ablation 조기 발견.
9. 체크포인트: 실험 계획을 사용자에게 보고, 승인 후 구현 진행.

### Phase 3.5: 실험 구현 (engineer)
10. **experiment-engineer** (`subagent_type: general-purpose`) → 계획(`05`)을 실행 가능한 코드로 구현.
    - 먼저 워크스페이스 기존 자산(JSBSim 래퍼·PPO/SAC 등) 탐색·재사용. 코드는 프로젝트 내(`experiments/` 등)에, 매니페스트는 `05b`에.
    - **smoke test 필수** (제안·baseline·ablation 각각). 통과 후 실행.
11. 실행 분기:
    - **단시간·자원 충분** → engineer가 다중 시드 실행, raw 결과를 약속 경로에 저장.
    - **장시간 학습** → 즉시 실행 가능한 코드 + 명령어 + 예상 소요를 매니페스트에 명시하고 **사용자에게 인계**(코드 실행은 사용자 자원에서). 사용자 실행 결과를 다시 받아 Phase 4로.
12. 체크포인트: 구현·smoke 결과를 사용자에게 보고.

### Phase 4: 결과 정리 (engineer 실행 결과 또는 사용자 raw 결과 입력 후)
13. **experiment-architect** → engineer/사용자가 산출한 raw 결과를 정리(`06`), 가설 판정.
    - 결과가 가설과 충돌하면 strategist에 알려 가설 수정(부분 재실행).
    - 구현·실행에서 비정상(발산·NaN)이 보고되면 engineer와 함께 원인 점검.
13.5. **research-director** → 정리된 결과(`06`) 기준 **go/no-go** 판정(`00` 갱신): 지금 논문화 진행인가, 보강(예: 수렴 상한·누락 ablation·confound 분리) 후인가, Plan B(benchmark/negative-result)인가. 보강이면 우선순위를 architect/engineer에 디렉팅한 뒤 집필 진입.

### Phase 5: 집필 (생성)
14. **academic-writer** → 전 산출물 통합, 한국어 초안(`07`) 집필.
15. 체크포인트: 한국어 초안을 사용자에게 보고.

### Phase 6: 심층 리뷰 + 개정 (검증 루프)
16. **critical-reviewer** → 초안 적대적 리뷰(`08`), 개선 Top N 도출.
17. **academic-writer** → Major 지적부터 반영해 개정. 결과/주장 충돌은 architect/strategist 확인.
18. 리뷰↔개정을 사용자 만족 또는 유의미한 개선 소진까지 반복(보통 1~2 라운드).
19. **academic-writer** → 영어 최종화(`09`). 사용자 지정 경로에 출력.

### Phase 7: 마무리
20. 산출물 요약 + 잔여 TODO 보고. **피드백 요청**("워크플로우·팀 구성·결과에서 바꿀 점이 있나요?").
21. 피드백 있으면 하네스 진화(에이전트/스킬/오케스트레이터 수정 + CLAUDE.md 변경 이력 기록).

## 에러 핸들링

- **조사 빈약** → surveyor 검색어 일반화 1회 재시도. 그래도 희소하면 "선행 연구 희소"를 갭 근거로 기록.
- **에이전트 1회 실패** → 1회 재시도. 재실패 시 해당 산출물 없이 진행하되 보고서에 누락 명시.
- **smoke test 실패** → engineer가 디버깅·재시도. 계획 결함이면 architect에 통지 후 설계 수정.
- **장시간 학습** → engineer가 실행 코드+명령어를 인계, 사용자 실행 결과를 받아 Phase 4 진행(파이프라인 일시 정지 가능).
- **상충 데이터**(논문 간/결과 간) → 삭제 금지, 출처 병기.
- **결과↔가설 충돌** → 결과 우선, 가설을 수정(strategist 부분 재실행). 결과를 미화하지 않음.
- **근거 산출물 누락** → 집필 시 `[TODO]` 표시, 담당 에이전트에 요청. 추측 금지.

## 체크포인트 원칙

연구 방향을 좌우하는 지점(주제 확정, 갭·가설 승인, 실험 계획 확정)에서는 **반드시 사용자 확인**을 받는다. 잘못된 방향으로 전체 파이프라인이 흐르는 것을 막는다.

## 팀 크기·재구성

7인은 대규모 팀이다. 세션당 한 팀만 활성화되므로, 전 Phase를 한 팀으로 운영하되 산출물은 파일로 핸드오프한다. research-director(PI)는 전 Phase에 상주하되 전략 체크포인트(Phase 2.5·4.5)에서만 능동 개입한다. 장기 중단(장시간 학습 인계 포함) 후 재개 시 `_workspace/` 파일과 `05b` 매니페스트로 상태를 복원한다.

## 테스트 시나리오

**정상 흐름:** 사용자 "강화학습 기반 공중 교전 정책에 대한 논문 쓰고 싶어" → Phase 0(초기) → 팀 구성 → 주제·조사(체크포인트) → 갭·가설 + **PI 방향 검토**(체크포인트) → 실험 계획(체크포인트) → **실험 구현(engineer: 기존 자산 재사용·smoke test·실행/인계)** → 결과 정리 + **PI go/no-go 판정** → 한국어 초안 → 리뷰·개정 → 영어 최종 → 피드백 요청.

**방향 검토 단독 흐름:** 사용자 "지금 데이터로 논문화 가능한가? 어느 실험을 먼저 해야 해?" → Phase 0이 방향 검토·디렉팅 요청으로 판별 → **research-director만 단독 호출** → 코드·`results/`·`docs/`·`_workspace/` 종합 진단 → `00_director_direction.md`에 우선순위표 + go/no-go + 디렉티브 → 사용자 보고(파이프라인 전체는 돌리지 않음).

**구현 인계 흐름:** 실험 계획 승인 후 → engineer가 코드 구현·smoke test 통과 → 장시간 학습이라 매니페스트(`05b`)에 명령어 인계 → 사용자가 자원에서 실행 → raw 결과 반환 → architect가 `06`으로 정리.

**부분 재실행 흐름:** 사용자 "리뷰 반영해서 Method 섹션만 다시 써줘" → Phase 0이 `_workspace/` 감지 → 부분 재실행 → academic-writer가 `08_review`·기존 `07` 읽고 Method만 개정 → 나머지 보존.

**에러 흐름:** 실험 결과가 가설을 기각 → architect가 `06`에 기각 판정 기록 → strategist에 통지 → 가설 수정(`04` 갱신) → writer가 Discussion에 부정 결과를 정직하게 반영.
