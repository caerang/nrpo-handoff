#!/usr/bin/env bash
# LaTeX 논문/포스터 PDF 컴파일 헬퍼.
# latex 전용 Docker 서비스 안에서 실행하는 것을 전제로 한다:
#   docker compose run --rm latex bash scripts/compile_latex.sh <dir> [main_basename]
#
# 인자:
#   $1 = .tex가 있는 디렉토리 (예: docs/poster-en)
#   $2 = main 파일 basename (확장자 없이, 기본값 "main")
#
# 동작: pdflatex → bibtex → pdflatex → pdflatex, 그 후 페이지 수/undefined ref/에러 보고.
set -euo pipefail

DIR="${1:?사용법: compile_latex.sh <dir> [main_basename]}"
BASE="${2:-main}"

if ! command -v pdflatex >/dev/null 2>&1; then
  echo "ERROR: pdflatex 없음. 'docker compose run --rm latex ...'로 실행하세요." >&2
  exit 127
fi

cd "$DIR"
echo "=== compiling $DIR/$BASE.tex ==="

pdflatex -interaction=nonstopmode -halt-on-error "$BASE.tex" >/tmp/p1.log 2>&1; echo "  pdflatex(1) exit=$?"
# references.bib + \bibliography 가 있을 때만 bibtex 실행
if [ -f references.bib ] && grep -q '\\bibliography' "$BASE.tex"; then
  bibtex "$BASE" >/tmp/bib.log 2>&1 && echo "  bibtex exit=0" || echo "  bibtex exit=$? (경고는 무시 가능)"
fi
pdflatex -interaction=nonstopmode -halt-on-error "$BASE.tex" >/tmp/p2.log 2>&1; echo "  pdflatex(2) exit=$?"
pdflatex -interaction=nonstopmode -halt-on-error "$BASE.tex" >/tmp/p3.log 2>&1; echo "  pdflatex(3) exit=$?"

echo "=== result ==="
if [ -f "$BASE.pdf" ]; then
  ls -la "$BASE.pdf"
  if command -v pdfinfo >/dev/null 2>&1; then
    pdfinfo "$BASE.pdf" | grep -i '^Pages'
  fi
else
  echo "ERROR: $BASE.pdf 생성 실패. 마지막 로그:" >&2
  tail -25 /tmp/p3.log >&2
  exit 1
fi

echo "=== undefined refs / citation warnings ==="
grep -iE "undefined|LaTeX Warning: Reference|Citation .* undefined" "$BASE.log" | head || echo "(없음)"

echo "=== errors (있으면) ==="
grep -iE "^!|Emergency stop|Fatal error" /tmp/p3.log | head || echo "(없음)"
