#!/usr/bin/env sh
# Rebuild the PDF manuals from the Markdown sources (needs pandoc and XeLaTeX with fvextra).
cd "$(dirname "$0")"
for pair in user_guide:DeepRBF_User_Guide technical_reference:DeepRBF_Technical_Reference; do
  src=${pair%%:*}; out=${pair#*:}
  pandoc "$src.md" -o "$out.pdf" --pdf-engine=xelatex --toc -H pdf_header.tex \
    -V geometry:margin=2.2cm -V fontsize=11pt -V colorlinks=true -V linkcolor=blue \
    -V mainfont="DejaVu Serif" -V monofont="DejaVu Sans Mono"
done
