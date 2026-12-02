#!/usr/bin/env bash
# Run each English question once per prompt and print what the model said.
# Two questions (time, tomorrow's weather) cannot be answered without tools; a good prompt
# makes the model say so instead of inventing an answer.
set -euo pipefail
cd "$(dirname "$0")"
FIX=/opt/stacks/minicpm-duplex-poc/fixtures/en
DEFAULT=""
GROUNDED="You are a voice assistant on a live call. You have no clock, internet, calendar, or tools, so never state the current time, date, weather, news, prices, codes, or account details: say you cannot see that and offer what you can do. Never invent facts, numbers, or names. Answer in one or two short spoken sentences. If you did not catch something, ask briefly."
WARM="You are a friendly, relaxed person chatting on a live voice call. Talk casually and warmly, like a real person, using contractions. Keep every reply to one or two short sentences, then stop and let the other person talk. You have no clock, internet, or tools, so if asked the time, date, weather, news, prices, or any code or account detail, say you can't see that right now. Never make up facts, numbers, or names."
NAMES=${NAMES:-default grounded warm}
for name in $NAMES; do
  case $name in default) prompt=$DEFAULT;; grounded) prompt=$GROUNDED;; warm) prompt=$WARM;; esac
  for q in en_time en_weather en_chat en_know; do
    out=$(python3 bench_duplex.py --runs 1 --wav "$FIX/$q.wav" --prompt "$prompt" 2>&1 | grep '"run"' || echo '{"text":"NO_OUTPUT"}')
    echo "$name $q $(python3 -c 'import json,sys;d=json.loads(sys.stdin.read());print(round(d.get("first_audio_s") or -1,2),"|",d.get("text","").strip()[:150])' <<<"$out")"
  done
done
