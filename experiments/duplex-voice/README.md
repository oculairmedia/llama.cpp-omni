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
