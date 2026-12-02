# Duplex voice experiment

Self-hosted MiniCPM-o 4.5 full-duplex voice on one RTX 3090, using this fork's C++ server.
Goal: a cheap self-hosted realtime voice backend to sit beside hosted realtime APIs.

## Layout

- `web/` — browser test harness (`index.html`) and the aiohttp proxy (`server.py`, port 18765 → server 19060).
  Not committed: `web/voices/`, onnxruntime-web files, `silero_vad.onnx`.
- `scripts/POST-RESTART.sh` — recreates the server container and proxy after a host reboot.
- `scripts/prepare_voices.py` — turns source WAVs into Token2Wav prompt bundles plus browser reference clips.
- `scripts/export_voice_caches.cpp` — bakes each bundle into `voices/<id>/prompt_cache.gguf`.
- `scripts/bench_duplex.py` — repeatable latency benchmark against `/backend`.

## Server changes on this branch

- Duplex system prompt is placed inside the duplex control tags instead of overwriting them.
- `session.init` accepts `config.voice_preset` (+ `flow_steps`, `flow_temperature`); the Token2Wav
  stream cache is switched in place, and an unknown or failed preset closes the session instead of
  silently using the default voice.
- Speech-turn gate: synthesized audio for one utterance keeps one response id and cannot leak after
  a cancel or a superseded turn.
- Owed-text drain: the talker is not allowed to end a turn early while conditioned text is still unspoken.

## Known constraints

- F16 backbone + 4k context uses ~20 GB; reference-audio encoding needs extra headroom. The Baken
  Fluid and Reverb services had to be stopped for custom voices to work on a 24 GB card.
- Single active session per server.
- Voice cache `n_timesteps` must match the requested flow steps (built-in cache: 5, presets: 8).

## Voice sample licensing

- Peter, Stuart: Kyutai `voice-zero` (LibriVox), CC0.
- Alba: Kyutai `alba-mackenna`, CC BY 4.0 — attribute Alba MacKenna.
- Heart: Kokoro-82M sample output, Apache-2.0.
- MiniCPM English: OpenBMB demo reference audio.

## Measured results (RTX 3090, caller.wav, warm sessions unless noted)

| Configuration | First audio after caller stops | Session start | GPU memory | Notes |
|---|---|---|---|---|
| F16 baseline | 1.06 s median | 29.6 s | ~20 GB | invented an inventory code in 2 of 3 replies |
| F16 + fast first audio | 1.00 s | 18.8 s | ~20 GB | |
| F16 + fast first audio + persistent embedding cache | 0.88 s | 0.15 s | ~20 GB | warm start fix is the large win |
| **F16 + all above + warm grounded prompt + newline trim (deployed)** | **0.34 s** | **0.15 s** | **21 GB** | all replies honest; one reply restarted its opening phrase |
| Q8 + same | 0.16–0.24 s | 0.14 s | 13.6 GB | often starts before the caller finishes; repeated and garbled replies, one invented code |
| Q8 + layers 14–17 repeated (no training) | 0.31 s | 0.15 s | 14.4 GB | switched to Chinese once, leaked reasoning aloud once, rambled; rejected |

Prompt check (four English questions, two needing tools): the default prompt invented the time;
the warm grounded prompt (now the server default) answered all four correctly with natural small talk.

Deployed: F16. Q8 is faster on paper but repeated and garbled replies in the final check.
Reference voices still work (Peter: 0.56 s, honest reply). Fluid and Reverb must stay stopped
for custom voices on a 24 GB card.

Layer looping without a repair fine-tune damaged MiniCPM-o's language control. Keep the script
(`gguf_repeat_layers.py`) for a future LoRA-repair experiment; don't deploy unrepaired loops.

## Agent handoff demo

MiniCPM-o has tool-call tokens, but OpenBMB states the duplex realtime path has no tool protocol
(issue #1110). So the decision is made beside the model, on the user's own words:

1. `web/server.py` (proxy) taps the mic stream; `web/handoff.py` cuts utterances by energy and
   transcribes them with local Fluid STT (port 8882, must be running).
2. A small router (Haiku 5.5 via LiteLLM) decides whether the request needs real work.
3. `web/voice_worker.py` does the work in the background with read-only tools (current time,
   SearXNG search). It cannot run commands or change anything.
4. The proxy sends `input.text` to the server, which prefills it as a system turn before the next
   decode: first "checking", then the answer. The voice model relays it in its own voice.

Page: "Agent handoff" checkbox plus an activity panel (Heard / No tool / Working / Answer).

Measured (en_* clips, through the proxy): weather handed off, answered in ~9-11 s, relayed;
time answered in ~3 s, relayed; chat and science skipped and answered directly.
Known rough edges: the voice sometimes starts guessing before the answer arrives; it can say
"let me check" even when it answers itself; injected text adds ~30 tokens per note.

A Letta Code agent (`voice-worker`) was created but not used: its shell could not be removed
with toolset or deny settings, and a speech-driven agent must not have a shell.

## Tyger on a second machine

Tyger runs on the Windows workstation's RTX 2080 Ti (192.168.50.247:8890), freeing ~2.5 GB on the
voice host's 3090. `tyger/start-windows.bat` pins it by GPU UUID (PyTorch numbers the GPUs
differently from nvidia-smi), binds 0.0.0.0, and runs as the `TygerService` scheduled task at logon.
A firewall rule allows port 8890 from the voice host only. Its venv inherits the system torch
(2.7.1+cu126) and adds transformers 5.24; the system Python is untouched.
Measured: a hop round trip over the LAN is 66 ms median, 94 ms p90 (budget 320 ms). Handoff and
barge-in behave as they did locally. The proxy uses `VOICE_TYGER_URL`; if the box is down it falls
back to the energy timer and Fluid.
