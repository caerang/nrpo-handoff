# 지도교수 전달 패키지 (handoff) — swarm-grpo / NRPO

> 파일명 앞 번호 = **읽는 순서**. 현재 결론(정직한 음성/진단 결과)과 **일관된 문서만** 큐레이션했습니다.
> (옛 "NRPO 승리 / Signal Degradation 핵심 발견" 프레임 문서는 의도적으로 제외.)

## 시작 (01–03)

- **`01_handoff-summary-for-advisor.md`** — 시작. 연구 제안·설계·경과·결과·산출물을 한눈에.
- **`02_paper_main_v3.pdf`** — 현재 정직한 음성/진단 논문(결론의 정본). 소스: `02_paper_main_v3.tex`.
- **`03_internal-report-nrpo-largeN.md`** — 종합 기술 보고(출발→실험→이론→결론).

## 실험 결과 (04–09, E1→E6 순)

- `04_result_summary.md` (+`.csv`) — **E1**: matched-footing 재집계(H1 공정 검증).
- `05_denom-swap-results.md` — **E2**: 분모 교체(drift 제거하나 성능 우위 없음).
- `06_trend-phase1-results.md` — **E3(핵심)**: N-scan(N=5~50) → 대규모 우위 가설 KILL.
- `07_nrpo-rootcause-explained-ko.md` — **E4**: 근본 원인(분자=Laplacian이 common mode 제거) 직관 해설.
- `08_a1c1-results.md` — **E5**: 귀인(이웃·step·KL 레버 아님, 이득=학습 튜닝).
- `09_disturbance-results.md` — **E6**: 외란 regime(양성처럼 보이나 contrived → 우월성 근거 불채택).

## 포지셔닝·이론·재현 (10–15)

- `10_paper-analysis-wolpert-tumer-coin.md`, `11_paper-analysis-agogino-tumer-2004.md` — **E7**: 선행(factoredness/difference-reward) 대비 novelty 정직 스코핑.
- `12_nrpo-laplacian-proof.md` — Laplacian 동치 증명(이론 백업).
- `13_trend-test-plan.md` — 사전등록(반증 조건) 설계(엄밀성).
- `14_nrpo-research-proposal.md` — 원래 동기·가설 (※ 음성 결론 *이전* 작성 — 맥락용).
- `15_how-to-run-experiments.md` — 코드 실행/재현 방법.

## 코드

코드 본체는 repo의 `src/`(알고리즘·환경·학습), `tests/`(단위테스트), `scripts/`(런처·집계), 결과는 `results/` 참조.
