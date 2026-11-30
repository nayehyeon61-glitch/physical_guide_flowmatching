# 32년 학습 실험 연구 기록 (research record)

1.5° 일평균 ERA5로 **1980–2011년(32년)** 을 학습한 KAI ++ 실험(KAI, 미세조정 KAI, U-Net core 둘, blend)의 연구 기록, 실험 로그, 메모를 한곳에 모은 폴더입니다. 기존 기준 모델(ClimODE, NeuralGCM, WeatherBench 모델, 우리의 이전 모델) 결과도 같은 형식으로 정리했습니다.

- 만든 날: 2026-11-30 (KST). 시간은 모두 KST, 이득(%)은 모두 **+ = 좋아짐, − = 나빠짐**.
- 사람이 읽을 요약: [`00_overview.md`](00_overview.md) → PDF [`03_results/32년_학습_결과_정리.pdf`](03_results/32년_학습_결과_정리.pdf)
- Coding Agent가 읽을 기계용 파일: [`02_experiments/experiments.jsonl`](02_experiments/experiments.jsonl), [`03_results/summary_32y.json`](03_results/summary_32y.json), [`04_baselines/baselines.json`](04_baselines/baselines.json)

## 폴더 구조

| 경로 | 내용 | 누가 언제 고치나 |
|---|---|---|
| `00_overview.md` | 연구 질문, 가설, 모델 계보, 현재 최고 모델, 핵심 수치 한 장 | 결론이 바뀔 때 |
| `01_research_log.md` | 날짜순 연구 기록 (요청, 결정, 실행, 결과) | 매 사건마다 맨 아래에 한 줄 추가 |
| `02_experiments/` | 실험 하나당 파일 하나 (`E##_이름.md`) + 등록부 `experiments.jsonl` + `_TEMPLATE.md` | 실험을 시작할 때 만들고, 끝나면 결과·판정 채움 |
| `03_results/` | 표, 근사 계산값(csv/json), 그림, PDF, 그림을 다시 만드는 스크립트 | 새 점수가 나올 때 |
| `04_baselines/` | 기준 모델 결과와 **비교 가능성 표**(격자, 테스트 연도, 초기장, 평균 방식) | 기준 실행이 새로 끝날 때 |
| `05_notes/` | 취약점 목록, 결정 기록, 열린 질문, 규칙(부호, ACC 정의, 대조) | 수시로 |
| `06_sources.md` | 원 자료 위치 (git 브랜치/커밋, 프로젝트 파일, 원 문서) | 자료가 생길 때 |

## Coding Agent 사용 규칙

1. **새 실험**: `02_experiments/_TEMPLATE.md`를 복사해 `E##_이름.md`를 만들고, `experiments.jsonl`에 한 줄(JSON 한 개)을 추가합니다. `status`는 `planned → running → done | failed`.
2. **결과 보고 전 확인**: 모든 장기(5–10일) 이득은 `05_notes/conventions.md`의 대조(감쇠 대조, 같은 매끄러움)와 함께 적습니다. 원본 KAI 대비 이득만 적지 않습니다.
3. **기준 모델과 비교**: `04_baselines/README.md`의 비교 가능성 표에서 같은 격자·연도·평균 방식인지 먼저 봅니다. 다르면 "직접 비교 불가"라고 적습니다.
4. **근사값 표시**: 반올림된 표에서 다시 계산한 값은 "근사"라고 적습니다.
5. **기록**: 실행 시작, 끝, 사람의 결정은 `01_research_log.md`에 한 줄씩 남깁니다.
