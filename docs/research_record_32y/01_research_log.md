# 연구 기록 (날짜순, KST)

형식: `날짜 시각 | 종류 | 내용 | 근거`. 종류 = 요청(사람), 결정(사람), 실행, 결과, 분석, 계획. 새 사건은 맨 아래에 추가합니다.

## 배경 (4년 학습, 1.5°)

| 시각 | 종류 | 내용 | 근거 |
|---|---|---|---|
| 11-12 | 결과 | + 버전 (KAI + core 하나, 4년, L40S): blend vs KAI +1.8/+2.5/+5.8/+9.0/+10.9 %, 10일 이득 대부분 감쇠 | memory kai-plus-1p5-gpu-results |
| 11-12 19:09 | 결정 | 교수님용 PDF: "10일 +12 % 강조", 감쇠 비교는 해석 절 한 문단 | memory professor-report-blend |
| 11-13 12:29 | 요청 | "원래 연도(약 30년)로 ++ core, KAI, blend까지 학습하려면 명령어는?" | memory kai-plusplus-32y-run |
| 11-13 12:55 | 계획 | 32년 명령 전달: `CORE=0 TRAIN_YEARS=1980..2011 KAI_ITERS=160000` 다음 `PLUS=0 CORE_ITERS=48000` (반복 수 = 4년 x 8). 예상 GPU 하나 ~15일 | `docs/kai_tendency_plusplus.md` 7절 |
| 11-13 22:20 | 결과 | ++ u64 4년: 혼합 vs KAI +3.5/+6.1/+9.8/+13.2/+15.9 %, 감쇠 대조 대비 +4.5/+3.3/+3.4/+2.1/**−2.4** % | `docs/kai_tendency_plusplus.md` 9절 |
| 11-14 ~ 11-15 | 결과 | 시간 확장 시험: 연도만 늘려서는 안 되고 반복 수·용량이 중요. 시간 적응 구조 불필요 → 드라이버에 TIME, GAP 설정 추가 | memory kai-time-extension-t2b-results, kai-plusplus-time-settings |
| 11-15 19:02 | 실행 | **32년 실행 시작** (tmux `kai32y`, GPU 0 RTX PRO 6000 Blackwell, `runs/kaiplus_1p5_daily_32y`) | 32년 문서 2절 |
| 11-16 13:37 | 결과 | core 크기 사다리: "폭 먼저, 반복은 연도에 비례, gap으로 판단" | memory kai-core-scaling-final |

## 실행 기간 중 (병렬로 진행한 5.625° 연구)

| 시각 | 종류 | 내용 | 근거 |
|---|---|---|---|
| 11-17 ~ 11-18 | 결과 | 칼만 섬 구조: 단순 blend 대비 6–10일 +0.5~+1.1 % (같은 매끄러움), 최고 D3 10일 nRMSE 0.454, ACC 0.378 | memory kai-island-vs-simple-blend, kai-island-members-operator |
| 11-17 22:22 | 요청 | "37년이면 더 좋아야" → 강한 KAI(x8) 섬 시험 | memory kai-strong-kai-island-test |
| 11-20 12:30 | 요청 | 칼만 섬 + 버전 (1.5°, 10 / 32년) 드라이버 | memory kai-island-plus-1p5 |
| 11-20 14:05 | 결과 | `run_kai_island_plus.sh` 커밋 2093d5e, CPU smoke만 통과, GPU 미실행 | 같은 곳 |

## 32년 결과

| 시각 | 종류 | 내용 | 근거 |
|---|---|---|---|
| 11-26 11:40 | 실행 | **32년 실행 종료** (종료 코드 0). KAI 27.7 h, core 각 108.7 / 111.2 h | 32년 문서 2절 |
| 11-29 20:22 | 요청 | 1/3/5/7/10일 비교 기준 (NeuralGCM 10일 + D3 CPU 재학습) | memory cmp10-baseline |
| 11-29 20:25 | 결과 | 32년 전체 변수 비교 그림 커밋 (owner 서버의 Claude) | 브랜치 wjjayb |
| 11-29 20:31 | 결과 | 32년 결과 요약 문서 커밋: ++ blend 최고, 602/43칸, gap KAI +9.2 % / core +1.6 % | `docs/kai_tendency_plusplus_1p5_daily_32y.md` |
| 11-30 05:45 | 결과 | NeuralGCM 18 IC (2020) 일평균: z500 32/116/275/470/695 | `04_baselines/neuralgcm_18ic_daily.md` |
| 11-30 10:18 | 요청 | "32년치 결과 정리 PDF와 결과 정리" | 이 스레드 |
| 11-30 10:24 | 분석 | 감쇠 대조 분해: core 몫 +5.8/+3.2/+3.4/+3.4/+2.1 % (근사), 320칸 중 313칸 좋음. core 단독은 감쇠 대조에 모든 선행에서 짐 | E06 |
| 11-30 10:24 | 결과 | PDF 전달 (10쪽) | `03_results/32년_학습_결과_정리.pdf` |
| 11-30 10:24 | 요청 | 32년 실험의 연구 기록·실험 로그·메모를 구조화한 폴더 (ClimODE, NeuralGCM 결과 포함) | 이 폴더 |
