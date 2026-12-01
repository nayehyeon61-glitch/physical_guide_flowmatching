# PaperOrchestra 논문 작성 테스트: tendency core (32년 ++ blend)

[PaperOrchestra](https://github.com/Ar9av/PaperOrchestra)의 입력 형식대로 만든 workspace입니다. 논문의 주 아이디어는 **tendency core**, 주 실험은 **32년(1980–2011) 학습 ++ blend**입니다. 칼만 섬 결과는 넣지 않았습니다.

## 들어 있는 것 (`workspace/inputs/`)

| 파일 | PaperOrchestra 기호 | 내용 |
|---|---|---|
| `idea.md` | I (Dense) | 문제, 가설(감쇠 대조로 반증 가능), G(x) 원시방정식 항, tendency core 구조, ++ blend 식, 대조, 기대 기여 |
| `experimental_log.md` | E | 설정, 32년 결과 표(전체, 변수별, 감쇠 대조 분해, 4년 vs 32년, gap), 이전 실험(5.625° G/메모리 ablation, GroupNorm, 연결 위치, scaling, 1.5° 4년, PINN loss 경로), ClimODE / NeuralGCM / WB2 기준(비교 가능성 표 포함), 관찰과 한계 |
| `template.tex` | T | NeurIPS 2026 (`neurips_2026.sty`, 익명 제출 기본), 절: Introduction, Related Work, Method, Experiments, Limitations, Conclusion, Appendix, Checklist |
| `conference_guidelines.md` | G | 본문 9쪽, 문헌 cutoff 2026-11-30, 부호(+ = 좋아짐), 감쇠 대조 필수, 기준 모델 비교 문구 규칙 |
| `figures/` | F | 32년 전체 점수 그림, 65채널 히트맵 (영문) |
| `neurips_2026.sty`, `checklist.tex` | | 템플릿 부속. 컴파일 전에 `drafts/`, `final/`로 복사 |
| `data/` | (참고용) | `plot_data/` 그림용 csv (전체 skill 1/3/5/10일, 변수별 RMSE 1/3/5/7/10일), `results_32y/` 32년 원 표·json (`test2018/`, `test2020/` 다른 테스트 연도 표 포함), `baselines/` ClimODE(step 22), NeuralGCM(step 23, 일평균 18 IC), WB2 표 |

수치는 모두 `docs/research_record_32y/`(실험 E01–E06, 기준 04_baselines)에서 옮겼습니다. 반올림 표에서 다시 계산한 감쇠 분해는 log에 "approximate"로 적었습니다.

## 실행 순서 (PaperOrchestra README의 Option A)

```bash
git clone https://github.com/Ar9av/PaperOrchestra.git ~/paper-orchestra
pip install -r ~/paper-orchestra/requirements.txt
for s in paper-orchestra outline-agent plotting-agent literature-review-agent \
         section-writing-agent content-refinement-agent claim-evidence-audit; do
  mkdir -p ~/.claude/skills && ln -sf ~/paper-orchestra/skills/$s ~/.claude/skills/$s
done

# 이 저장소에서 (pre-flight는 이미 통과: validate_inputs / check_idea_density / validate_consistency)
cd paper_orchestra
python ~/paper-orchestra/skills/paper-orchestra/scripts/validate_inputs.py --workspace workspace/
# 그 다음 Claude Code에 요청:  "Run the paper-orchestra pipeline on ./paper_orchestra/workspace"
# 컴파일:  cp workspace/inputs/{neurips_2026.sty,checklist.tex} workspace/final/ && cd workspace/final && latexmk -pdf paper.tex
```

LaTeX(`latexmk`)가 있는 환경이 필요합니다. 수치 주장 검증은 선택 단계 `claim-evidence-audit`을 켜는 것을 권합니다.

## 바꿀 수 있는 것

- 저자 이름을 넣으려면 `template.tex`의 `\usepackage{neurips_2026}`을 `\usepackage[preprint]{neurips_2026}`로.
- Sparse idea로 시험하려면 `idea.md`의 Methodology에서 식을 빼면 됩니다 (PaperOrchestra 논문의 ablation 조건).
