#!/usr/bin/env bash
# A/B the voice prompt on lookups: does the voice contradict itself before the helper answers?
# A "contradiction" = pre-answer speech that claims it can't find / doesn't know / can't see.
cd "$(dirname "$0")"
FIX=/opt/stacks/minicpm-duplex-poc/fixtures/en
for v in ${VARIANTS:-baseline structured}; do
  for i in $(seq 1 ${REPS:-3}); do
    for clip in en_weather en_time; do
      python3 -u handoff_e2e.py --wav $FIX/$clip.wav --listen 24 --prompt-variant $v 2>&1 | python3 -c '
import json,sys,re
raw=sys.stdin.read(); i=raw.find("{"); d=json.loads(raw[i:]) if i>=0 else {}
pre=d.get("said_before",""); post=d.get("said_after_result","")
bad=bool(re.search(r"(can.?t|cannot|couldn.?t|unable to|don.?t have|not able to|no access)\s+(find|see|check|access|get|tell|confirm|look)|not sure|don.?t know|real-time", pre, re.I))
ev={e["type"].split(".")[1]:e.get("t") for e in d.get("events",[])}
print("AB '"$v"' '"$clip"'", "contradiction="+str(bad), "relayed="+str(d.get("voice_relayed")), "start_t=",ev.get("start"), "| pre:", pre[:110].replace("\n"," "), "| post:", post[:90].replace("\n"," "))'
      sleep 2
    done
  done
done
