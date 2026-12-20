#!/bin/bash
# 由已執行的 notebook 產生報告 HTML（隱藏程式碼）與 PDF
set -e; cd "$(dirname "$0")"
./venv/bin/jupyter nbconvert --to html --no-input --output 台灣用電尖峰_機器學習期末專題_報告.html 台灣用電尖峰_機器學習期末專題.ipynb
./venv/bin/python - <<'PY'
p="台灣用電尖峰_機器學習期末專題_報告.html"; s=open(p,encoding="utf-8").read()
css="<style>body,.jp-RenderedHTMLCommon{font-family:'Noto Sans CJK TC',sans-serif!important} .jp-RenderedMarkdown td,.jp-RenderedMarkdown th{white-space:normal;min-width:5em;text-align:left!important;vertical-align:top} .jp-RenderedMarkdown td:first-child{min-width:7em} .jp-RenderedMarkdown td:nth-child(2){min-width:11em} @media print{.jp-Cell{break-inside:avoid-page} img{max-width:100%!important}}</style>"
s=s.replace("</head>", css+"</head>",1); open(p,"w",encoding="utf-8").write(s)
PY
google-chrome --headless=new --no-sandbox --disable-gpu --no-pdf-header-footer --print-to-pdf=台灣用電尖峰_機器學習期末專題_報告.pdf "file://$PWD/台灣用電尖峰_機器學習期末專題_報告.html" 2>/dev/null
