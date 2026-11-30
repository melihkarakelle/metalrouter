#!/bin/sh
# Route bench/<board>/board.dsn with fastroute and metalrouter, check both in KiCad DRC.
#   bench/run.sh <board dir> [fastroute|metalrouter|both]
set -e
: "${FASTROUTE:=$HOME/.kicad-mcp/fastroute/fastroute}"
cd "$(dirname "$0")/$1"
WHAT=${2:-both}
KPY=/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/3.9/bin/python3
PCB=$(ls unrouted.kicad_pcb 2>/dev/null || ls *.kicad_pcb | grep -v routed_ | head -1)
EDGE=$(python3 -c "import json,glob;print(json.load(open(glob.glob('*.kicad_pro')[0]))['board']['design_settings']['rules']['min_copper_edge_clearance']*1000)")
if [ "$WHAT" != metalrouter ]; then
  /usr/bin/time -p "${FASTROUTE:-fastroute}" -de board.dsn -do fastroute.ses --max-time=300 \
    --no-neckdown-classes=kicad_default,Power --multi-start=8 --report=fastroute.json \
    > fastroute.log 2>&1 || true
  echo "fastroute: $(grep '^real' fastroute.log) s"
  $KPY ../verify.py "$PCB" fastroute.ses routed_fastroute.kicad_pcb 2>/dev/null | tail -1
fi
if [ "$WHAT" != fastroute ]; then
  /usr/bin/time -p ../../.venv/bin/python ../../metalrouter.py -de board.dsn -do metalrouter.ses \
    --edge-clearance "$EDGE" --via-cost 80 --dir-penalty 0.3 --report metalrouter.json > metalrouter.log 2>&1
  echo "metalrouter: $(grep '^real' metalrouter.log) s | $(grep '^total' metalrouter.log)"
  $KPY ../verify.py "$PCB" metalrouter.ses routed_metalrouter.kicad_pcb 2>/dev/null | tail -1
fi
