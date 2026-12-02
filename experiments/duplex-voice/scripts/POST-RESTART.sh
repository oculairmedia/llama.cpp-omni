#!/usr/bin/env bash
# Post-host-restart recovery for the MiniCPM-o 4.5 duplex stack.
# Run from a fresh shell on the host after reboot. Safe to re-run.
set -e
BOLD='\033[1m'; RST='\033[0m'
step() { echo; echo "${BOLD}>> $*${RST}"; }

POC=/opt/stacks/minicpm-duplex-poc

step "1. Wait for dockerd"
for i in $(seq 1 90); do
  if timeout 5 docker info --format 'daemon-back' 2>/dev/null; then break; fi
  sleep 2
done
timeout 10 docker info --format 'containers: {{.Containers}}'

step "2. Clear stale minicpm-cpp-duplex record(s)"
timeout 60 docker rm -f minicpm-cpp-duplex 2>/dev/null && echo "removed old minicpm-cpp-duplex" || echo "old record already gone"
timeout 60 docker rm -f minicpm-cpp-duplex-f16 2>/dev/null && echo "removed stale minicpm-cpp-duplex-f16" || echo "f16 record already gone"

step "3. Create F16 container (fresh, binds live in the poc dir)"
timeout 90 docker run -d --name minicpm-cpp-duplex-f16 \
  --network host --gpus all --restart unless-stopped --stop-timeout 60 -w /src \
  -e LD_LIBRARY_PATH=/src/build-cuda/bin -e OMNI_FAST_FIRST_AUDIO=1 \
  -v $POC:/poc \
  -v $POC/omni:/src \
  -v /tmp/minicpm-cpp-out:/out \
  --entrypoint /opt/nvidia/nvidia_entrypoint.sh \
  nvidia/cuda:12.8.1-devel-ubuntu24.04 \
  ./build-cuda/bin/llama-omni-server --host 127.0.0.1 --port 19060 -c 4096 \
  -ctk q8_0 -ctv q8_0 -ngl 99 --repeat-penalty 1.05 --temp 0.7 -m /poc/MiniCPM-o-4_5-F16.gguf

step "4. Health check (model load can take several minutes)"
for i in $(seq 1 180); do
  if curl -fs --max-time 2 http://127.0.0.1:19060/health 2>/dev/null; then echo; echo "F16_HEALTHY"; break; fi
  sleep 3
done
timeout 10 docker logs --tail 5 minicpm-cpp-duplex-f16 2>&1

step "5. VRAM read"
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader

step "6. Web proxy (durable dir, VAD assets)"
cd $POC/web
nohup python3 server.py >proxy.log 2>&1 &
sleep 2
ss -tlnp | grep 18765 | tail -1
curl -fsS -o /dev/null -w 'port 18765: %{http_code}\n' http://127.0.0.1:18765/health || echo "proxy health not ready yet"

step "7. Done — hand to user for review"
echo "Stack up: model container + proxy. Open http://127.0.0.1:18765/ in your browser/mobile client."
