# GRPO의 Multi-agent 확장 — 연구 현황 (2026.04 기준)

> 영역: deep-research (concept-tutor 스킬과 별개). General-purpose agent로 arXiv / Semantic Scholar / OpenReview 등 조사. 사용자: GRPO를 swarm formation/control에 응용하려는 ML 재학습자.

## 핵심 발견 (5줄)

1. **GRPO의 multi-agent 확장은 2025년 중반부터 폭발적으로 등장한 매우 신생 분야**.
2. 발견된 논문들은 거의 전부 **LLM 에이전트 협업** 도메인 (MAGRPO, M-GRPO, GiGPO, MATPO, MHGPO 등).
3. **Swarm robotics / formation control에 GRPO를 직접 적용한 검증된 논문은 사실상 1편 — M²GRPO (2026.04)**.
4. Continuous control용 GRPO 이론 확장 (Khanda et al., 2025.07)은 단일 에이전트지만 swarm 확장의 수학적 출발점.
5. **"Swarm formation에 GRPO" 영역은 사실상 비어 있는 연구 갭** — 사용자에게 기회이자 위험.

## 검증된 핵심 논문 5편 (읽기 우선순위)

### 가장 swarm 관련성 높음

**[1] M²GRPO** — Mamba-based Multi-Agent GRPO for Biomimetic Underwater Robots Pursuit
- Feng, Wu, Wu, Gu, Yu | **arXiv:2604.19404** (2026.04, preprint)
- Mamba 정책 + group-relative advantage + CTDE. 수중 로봇 추격 (2-6 추격자, 4×4 m 풀 실증). MAPPO/HAPPO/MASAC 대비 우수.
- **Swarm 직결** — 사용자 baseline 후보 1순위.

**[2] CGRPA** — Curriculum Learning With Counterfactual Group Relative Policy Advantage
- Jin, Du, Liu, Kim | **arXiv:2506.07548** (2025.06)
- Counterfactual baseline + group-relative advantage로 credit assignment 해결. SMAC 벤치마크.
- Cooperative MARL의 credit 문제를 GRPO로 푸는 가장 가까운 비-LLM 작업.

**[3] GRPO Continuous Control** — Theoretical Framework for Robotic RL
- Khanda, Baqar, Chakrabarti, Changdar | **arXiv:2507.19555** (2025.07)
- Trajectory-based policy clustering, state-aware advantage estimation. 수렴성·복잡도 분석.
- 단일 에이전트지만 robotics용 GRPO 수학적 기반 — **수학 복기에 가장 유용**.

### 알고리즘 청사진 (LLM 도메인이지만 이식 가능)

**[4] MAGRPO** — LLM Collaboration With MARL
- Liu, Chen, Liang et al. | **arXiv:2508.04652** (2025.08)
- "Centralized group-relative advantage + decentralized execution" 정식화. **CTDE 패러다임 swarm 이식 청사진**.

**[5] GiGPO** — Group-in-Group Policy Optimization for LLM Agent Training
- Feng et al. | **NeurIPS 2025** (arXiv:2505.10978) — peer-reviewed (드물게)
- Episode-level + step-level 2층 그룹 구조. Multi-step credit assignment 아이디어 swarm에 참고 가능.

## 인접 LLM-domain GRPO 변종 (참고)

| 논문 | arXiv | 핵심 |
|------|-------|------|
| M-GRPO | 2511.13288 | 계층적 (planner+sub-agents), trajectory-alignment |
| MATPO | 2510.04678 | 단일 LLM 내 역할 분화 (planner/worker) |
| MHGPO | 2506.02718 | 이종 그룹 간 상대 advantage, MAPPO critic 비용 회피 |
| HGPO | 2602.22817 | Stepwise GRPO context bias 보정 (날짜 검증 필요) |
| Graph-GRPO | 2603.02701 | 검증 필요 |

## 검증 필요 / 미확인

- ACM Workshop "GRPO for Multi-Joint Dynamics" — DOI 직접 확보 필요
- G-MAPONet (MDPI Drones, UAV path planning) — 저자명 직접 확인 안 됨
- Low & Zhou (2025) cooperative MARL review — GRPO 언급 여부 미확인
- Noguer I Alonso "Mathematics of GRPO" (SSRN) — peer review 아님, 강의 노트 의심

## 검색에서 빈 영역

- "GRPO formation control" — 직접 매칭 없음
- "GRPO flocking", "GRPO consensus" — 없음
- AAMAS 2025/2026, CoRL, IROS의 swarm + GRPO — 없음 (시간차 추정)
- ICRA 2026, ICLR 2026 정식 채택 swarm-GRPO — 미발견

→ **사용자가 진입할 명확한 갭**.

## 추천 다음 단계

**읽기 우선순위**:
1. Khanda et al. (2507.19555) — robotics용 GRPO 수학
2. M²GRPO (2604.19404) — 현존 가장 swarm-인접 검증 논문, 실험 셋업이 사용자 baseline
3. MAGRPO (2508.04652) — CTDE 정식화 부분만 정독, LLM 부분은 skip
4. CGRPA (2506.07548) — SMAC 비교, credit assignment

**연구 진입 전략**:
- M²GRPO를 baseline으로 선언 → **formation control 태스크 (거리 유지, leader-follower, V-formation)**에 이식이 가장 빠른 contribution path.
- MAGRPO/M²GRPO의 advantage 계산식 그대로 + reward를 swarm formation error로 교체 = minimal 실험.
- 수학 복기 핵심 3개: **PPO-clip, group-mean baseline, KL regularization to reference policy** — rusty math user에게 부담 적음.

**직접 확인 권장**:
- OpenReview에서 ICLR 2026 submissions의 "GRPO + multi-agent/swarm" still-under-review 검색
- AAMAS 2026 (2026.05) accepted papers — 게시되면 즉시 확인

## 출처 (검증된 arXiv 링크)

- M-GRPO: https://arxiv.org/abs/2511.13288
- MAGRPO: https://arxiv.org/abs/2508.04652
- M²GRPO: https://arxiv.org/abs/2604.19404
- MHGPO: https://arxiv.org/abs/2506.02718
- CGRPA: https://arxiv.org/abs/2506.07548
- GRPO continuous control: https://arxiv.org/abs/2507.19555
- GiGPO: https://arxiv.org/abs/2505.10978
- MATPO: https://arxiv.org/abs/2510.04678
- verl-agent (multi-agent GRPO/RLOO/GiGPO 구현): https://github.com/langfengQ/verl-agent
- UAV MARL survey (참고): https://www.mdpi.com/2504-446X/9/7/484
