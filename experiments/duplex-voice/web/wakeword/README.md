# Wake-word models (not committed)

openWakeWord v0.5.1 ONNX models, served from `/static/wakeword/`:

    for f in melspectrogram.onnx embedding_model.onnx hey_jarvis_v0.1.onnx alexa_v0.1.onnx hey_mycroft_v0.1.onnx; do
      curl -fsSLO "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/$f"
    done

A custom phrase is one more `<phrase>.onnx` here plus an `<option>` in the page's Phrase list.
