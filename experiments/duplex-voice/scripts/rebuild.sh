#!/usr/bin/env bash
# Incremental rebuild of libomni.so and llama-omni-server from this worktree, run inside the
# minicpm-cpp-duplex-f16 container. Reuses the CMake objects in /src/build-cuda for files this
# branch does not touch. Objects go to /src/build-voice so they survive container recreation.
# Usage (host): docker exec minicpm-cpp-duplex-f16 bash /src/.letta/worktrees/duplex-reference-cache/experiments/duplex-voice/scripts/rebuild.sh
set -euo pipefail
WT=/src/.letta/worktrees/duplex-reference-cache
OUT=/src/build-voice
BIN=/src/build-cuda/bin
mkdir -p "$OUT"
DEFS_LIB="-DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DGGML_USE_CUDA -DLLAMA_BUILD -DLLAMA_SHARED -Domni_EXPORTS"
INC_LIB="-I$WT/tools/omni -I$WT -I$WT/vendor -I$WT/ggml/include -I$WT/include -I$WT/common"
DEFS_SRV="-DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DGGML_USE_CUDA -DLLAMA_SHARED"
INC_SRV="-I$WT/tools/server -I/src/build-cuda/tools/server -I$WT -I$WT/vendor/cpp-httplib -I$WT/vendor -I$WT/tools/omni -I$WT/ggml/include -I$WT/include -I$WT/common"

c++ $DEFS_LIB $INC_LIB -O3 -DNDEBUG -fPIC -c "$WT/tools/omni/omni.cpp"     -o "$OUT/omni.o"     2>"$OUT/omni.log"     & p1=$!
c++ $DEFS_LIB $INC_LIB -O3 -DNDEBUG -fPIC -c "$WT/tools/omni/audition.cpp" -o "$OUT/audition.o" 2>"$OUT/audition.log" & p2=$!
c++ $DEFS_SRV $INC_SRV -O3 -DNDEBUG       -c "$WT/tools/server/ws_handler.cpp" -o "$OUT/ws_handler.o" 2>"$OUT/ws.log" & p3=$!
fail=0
for p in $p1 $p2 $p3; do wait $p || fail=1; done
if [ $fail -ne 0 ]; then grep -h -B2 -A6 'error' "$OUT"/*.log | head -60; exit 1; fi

O=/src/build-cuda/tools/omni/CMakeFiles/omni.dir
c++ -fPIC -O3 -DNDEBUG -shared -Wl,-soname,libomni.so -o "$OUT/libomni.so" \
  "$OUT/omni.o" "$O/tts-condition-graph.cpp.o" "$OUT/audition.o" "$O/vision.cpp.o" \
  "$O/token2wav/token2wav-impl.cpp.o" "$O/token2wav/token2wav.cpp.o" \
  -Wl,-rpath,$BIN: $BIN/libllama-common.so.0.0.0 $BIN/libllama.so.0.0.0 $BIN/libggml.so.0.13.1 \
  $BIN/libggml-cpu.so.0.13.1 $BIN/libggml-cuda.so.0.13.1 $BIN/libggml-base.so.0.13.1 \
  /src/build-cuda/common/libllama-common-base.a

S=/src/build-cuda/tools/server/CMakeFiles/llama-omni-server.dir
c++ -O3 -DNDEBUG -Wl,-rpath-link,/usr/lib/x86_64-linux-gnu \
  "$S/server-omni.cpp.o" "$S/session.cpp.o" "$S/protocol.cpp.o" "$OUT/ws_handler.o" \
  -o "$OUT/llama-omni-server" -Wl,-rpath,$BIN: "$OUT/libomni.so" $BIN/libllama-common.so.0.0.0 \
  /src/build-cuda/vendor/cpp-httplib/libcpp-httplib.a /src/build-cuda/common/libllama-common-base.a \
  $BIN/libllama.so.0.0.0 $BIN/libggml.so.0.13.1 $BIN/libggml-cpu.so.0.13.1 $BIN/libggml-cuda.so.0.13.1 $BIN/libggml-base.so.0.13.1

stamp=$(date +%s)
cp "$BIN/libomni.so" "$BIN/libomni.so.bak.$stamp"
cp "$BIN/llama-omni-server" "$BIN/llama-omni-server.bak.$stamp"
cp "$OUT/libomni.so" "$BIN/libomni.so.next" && mv "$BIN/libomni.so.next" "$BIN/libomni.so"
cp "$OUT/llama-omni-server" "$BIN/llama-omni-server.next" && mv "$BIN/llama-omni-server.next" "$BIN/llama-omni-server"
echo "BUILD_OK backup=.bak.$stamp"
