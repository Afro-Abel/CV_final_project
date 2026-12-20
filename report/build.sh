#!/bin/sh
# Build final_report.pdf from final_report.md (needs pandoc and Google Chrome).
set -e
cd "$(dirname "$0")"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
pandoc final_report.md --standalone --embed-resources --css style.css \
  --metadata lang=en -o final_report.html
"$CHROME" --headless --disable-gpu --no-pdf-header-footer \
  --print-to-pdf="$PWD/final_report.pdf" "file://$PWD/final_report.html"
rm final_report.html
