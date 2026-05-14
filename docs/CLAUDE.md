# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this directory is

A **research notes workspace** for project `26_004-swarm-grpo` — extending GRPO (Group Relative Policy Optimization) to multi-agent swarm formation/control. There is no source code, build system, or test suite here. All contents are markdown notes plus one PDF text extraction.

The parent `paper-works/CLAUDE.md` defines the academic skill suite (`academic-pipeline`, `deep-research`, `academic-paper`, `academic-paper-reviewer`); do not duplicate that here. This file covers only what is local to `26_004-swarm-grpo`.

## File map (what each note is and which skill/mode produced it)

| File | Skill / Mode | Purpose |
|------|-------------|---------|
| `grpo-intuition.md` | `concept-tutor` → `intuition-first` | GRPO 직관 설명. 5분 RL 미니복습 → 비유 → 형식 → 재직관 → 응용 → 함정. |
| `grpo-swarm-learning-path.md` | `concept-tutor` → `prerequisite-recap` + `foundations-to-applications` (Stage 0) | Stage 0 (수학) → Stage 6 (GRPO↔Swarm) 의존 그래프와 학습 순서. |
| `grpo-multiagent-survey.md` | `deep-research` style | 2026-04 시점 multi-agent GRPO 논문 5편 + 인접 변종 + 검색 빈 영역. |
| `grpo-swarm-research-prospect.md` | 연구 평가 (직접 작성) | GRPO↔Formation 연결 지점 7개 + 논문거리 평가 + Angle 1-4 (algorithmic/empirical/theoretical/application-only). |
| `nrpo-research-proposal.md` | 연구 제안서 (직접 작성) | **NRPO: Neighbor-Relative Policy Optimization** 제안. 핵심 수식, Graph Laplacian 연결, 8주 계획, 가설 H1-H3. |
| `graph-laplacian-intuition.md` | `concept-tutor` → `intuition-first` | Graph Laplacian 직관 설명. NRPO baseline = $L_{rw} r$ 동치 명시. |
| `actor-critic.md` | `concept-tutor` → `foundations-to-applications` + `intuition-first` | Actor-Critic 완전 분해. REINFORCE → AC → PPO → GRPO 계보. |
| `rl-foundations-textbook.md` | `concept-tutor` style 자습서 | RL 기초 자습 소책자. MDP → Policy Gradient → AC → PPO → GRPO 6장. |
| `rl-math-prelude-textbook.md` | `concept-tutor` style 자습서 | RL 수학 자습서. gradient → chain rule → 기댓값 → log-derivative → KL divergence 8장. |
| `quick_review/m2grpo-paper-deep-dive.md` | `concept-tutor` → `paper-deep-dive` | M²GRPO (arXiv:2604.19404) 논문 해부. 약점 5개 도출. |
| `quick_review/m2grpo_extracted.txt` | — | M²GRPO PDF의 raw 텍스트 추출 산출물. 인용·검증의 1차 출처. |
| `quick_review/2402.03300_DeepSeekMath_GRPO.md` | `analyze-paper` | DeepSeekMath GRPO 원논문 (arXiv:2402.03300) 분석. Unified paradigm, 알고리즘 상세. |
| `quick_review/2402.03300_deepseekmath_extracted.txt` | — | DeepSeekMath PDF의 raw 텍스트 추출 산출물. |

When the user asks for a new note in one of these styles, follow the existing file's structure exactly — these were produced by the `concept-tutor` skill modes and the section ordering is part of the mode contract.

## User profile (load-bearing for tone and depth)

- **ML re-learner**: 학부 RL/수학을 들었으나 시간이 지나 흐릿함. 깊은 처음부터-증명 톤은 부담스럽지만 직관-수식-재직관 사이클은 환영.
- **End goal**: GRPO를 swarm formation/leader-follower/V-formation에 응용. 단순 LLM-RL 응용에는 관심 없음.
- **Default language**: 한국어 본문 + 영어 용어 병기 (`정책 / Policy`, `우위 / Advantage` 형태). 모든 기존 노트가 이 규칙. 새 노트도 동일하게.

## Substantive context that drives recommendations

- **M²GRPO is the only verified swarm-applied GRPO paper** as of 2026-04 (Feng et al., arXiv:2604.19404). 사용자의 1순위 baseline. `quick_review/m2grpo-paper-deep-dive.md`의 "본문 확인 필요" 마커는 텍스트 추출 한계 — 새 사실을 만들지 말고 마커를 보존할 것.
- **"GRPO + formation control" 영역은 거의 비어 있음** (`grpo-multiagent-survey.md` 검색 결과). 사용자에게 진입 갭이지만, 새 논문을 추천할 때 미검증 추측 인용은 금물 — 항상 arXiv ID/DOI로 검증 후 인용.
- **Two meanings of "group"**: (a) GRPO 원본 = 같은 prompt에 대한 응답 그룹, (b) Swarm = 에이전트 그룹. 이 둘을 같은 차원에서 섞지 말 것 — `grpo-swarm-learning-path.md` Stage 6에 명시된 핵심 혼동 지점.
- **NRPO 제안 완료**: `nrpo-research-proposal.md`에 Neighbor-Relative Policy Optimization 알고리즘 명세와 8주 연구 계획이 확정됨. 현재 연구 단계는 **코드 구현 직전** — 다음 실질적 단계는 Week 1 (PettingZoo 환경 셋업 + MAPPO sanity check). NRPO 핵심: group = 공간 이웃 에이전트, baseline = 이웃 평균 step-level 보상. Graph Laplacian $L_{rw}$와 수학적 동치.
- **DeepSeekMath GRPO 원논문 분석 완료**: `quick_review/2402.03300_DeepSeekMath_GRPO.md`. GRPO 원조 수식 (arXiv:2402.03300)의 KL-in-loss 방식과 M²GRPO의 KL 생략 대비 비교 가능.

## Available local tooling (from `.claude/settings.local.json`)

이 디렉토리는 다음에 대한 권한이 미리 허용되어 있음 — 추가 승인 요청 없이 사용 가능:

- arXiv API curl 호출 (`http://export.arxiv.org/api/query?...`)
- WebFetch: `arxiv.org`, `dl.acm.org`, `www.mdpi.com`
- PDF 텍스트 추출 도구 확인: `where pdftotext`, `python -c "import fitz"` (PyMuPDF), `python -c "import pypdf"`

새 논문을 노트로 가져올 때의 표준 흐름: arXiv ID 확보 → PDF 다운로드 → `pdftotext` 또는 PyMuPDF로 텍스트 추출 → `*_extracted.txt`로 저장 → 그 텍스트만을 1차 출처로 deep-dive 작성. LLM 메모리에서 논문 내용을 끌어다 쓰지 말 것 (anti-leakage).

## Conventions when editing or adding notes

- **수식 표기**: 인라인 `$...$`, 디스플레이 `$$...$$`. KaTeX 호환 표기만 사용.
- **테이블 사용**: "수식 ↔ 비유" 매핑, 논문 비교, 학습 단계 정리에 적극적으로 사용 (기존 4개 노트의 공통 패턴).
- **불확실성 표기**: 검증 안 된 것은 "**본문 확인 필요**" 또는 "검증 필요"로 명시 (m2grpo-paper-deep-dive.md의 패턴). 절대 채워 넣지 말 것.
- **출처 박스**: arXiv ID와 게재년도를 항상 함께 표기 (`arXiv:2604.19404 (2026.04)`).
- **다음 단계 섹션**: 모든 노트가 끝에 "다음 단계 / 다음 학습" 섹션을 둠. 새 노트도 이 관례를 유지.

## What this directory does NOT have

- 코드, requirements.txt, 테스트 — 없음. "어떻게 빌드/실행" 같은 질문은 이 디렉토리에 해당 없음.
- Git 저장소 — 이 디렉토리는 git 저장소가 아님 (`is a git repository: false`). git 명령을 제안하지 말 것.
- 시뮬레이션 환경 — PettingZoo/Isaac Gym 등은 학습 경로에서 언급만 됨. 실제 코드는 별도 디렉토리(`26_001`/`26_003` 등)에 있을 가능성 — 이 디렉토리에서 가정하지 말 것.
