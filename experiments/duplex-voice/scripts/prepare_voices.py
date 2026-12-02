#!/usr/bin/env python3
"""Build Token2Wav prompt bundles and web reference clips from source WAVs.

Usage: prepare_voices.py <token2wav_model_dir> <out_voices_dir> <web_voices_dir> id=label=path[=max_sec] ...

Writes per voice:
  <out>/<id>/bundle/{spk_f32.bin,prompt_tokens_i32.bin,prompt_mel_btc_f32.bin}
  <web>/<id>/{preview.wav,ref16k.f32}
Then run export_voice_caches to turn each bundle into prompt_cache.gguf.
Runs on CPU only so it does not compete with the model for VRAM.
"""
import json, os, sys
import numpy as np
import torch, torchaudio
import torchaudio.compliance.kaldi as kaldi
import onnxruntime, s3tokenizer
from stepaudio2.flashcosyvoice.utils.audio import mel_spectrogram

SILENCE_TOKEN = 4218


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    model_dir, out_dir, web_dir = sys.argv[1:4]
    specs = [s.split("=") for s in sys.argv[4:]]
    tok = s3tokenizer.load_model(f"{model_dir}/speech_tokenizer_v2_25hz.onnx").cpu().eval()
    opt = onnxruntime.SessionOptions(); opt.intra_op_num_threads = 4
    spk_model = onnxruntime.InferenceSession(f"{model_dir}/campplus.onnx", sess_options=opt,
                                             providers=["CPUExecutionProvider"])
    manifest = []
    with torch.inference_mode():
        for spec in specs:
            vid, label, src = spec[:3]
            max_sec = float(spec[3]) if len(spec) > 3 else 6.0
            wav, sr = torchaudio.load(src)
            wav = wav.mean(0, keepdim=True)
            wav = wav / (float(wav.abs().max()) or 1.0) * 0.65
            idx = torch.where(wav[0].abs() > 0.012)[0]
            if len(idx):
                wav = wav[:, max(0, int(idx[0]) - int(.08 * sr)):int(idx[-1]) + int(.12 * sr)]
            wav = wav[:, :int(max_sec * sr)]
            w16 = torchaudio.transforms.Resample(sr, 16000)(wav) if sr != 16000 else wav
            w24 = torchaudio.transforms.Resample(sr, 24000)(wav) if sr != 24000 else wav

            bdir = os.path.join(out_dir, vid, "bundle"); wdir = os.path.join(web_dir, vid)
            os.makedirs(bdir, exist_ok=True); os.makedirs(wdir, exist_ok=True)
            torchaudio.save(os.path.join(wdir, "preview.wav"), w24, 24000)
            w16[0].numpy().astype(np.float32).tofile(os.path.join(wdir, "ref16k.f32"))

            a16 = w16[0]
            mels, lens = s3tokenizer.padding([s3tokenizer.log_mel_spectrogram(a16)])
            toks, toks_len = tok.quantize(mels, lens)
            n = int(toks_len[0])
            tokens = torch.cat([toks[0, :n].to(torch.int32), torch.full((3,), SILENCE_TOKEN, dtype=torch.int32)])

            feat = kaldi.fbank(a16.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000)
            feat = feat - feat.mean(0, keepdim=True)
            spk = spk_model.run(None, {spk_model.get_inputs()[0].name: feat.unsqueeze(0).numpy()})[0]
            spk = spk.reshape(-1).astype(np.float32)
            assert spk.shape == (192,)

            mel = mel_spectrogram(w24).transpose(1, 2)
            t_mel = n * 2  # loader requires T_mel == (T_tokens - 3) * up_rate(2)
            if mel.shape[1] < t_mel:
                mel = torch.nn.functional.pad(mel, (0, 0, 0, t_mel - mel.shape[1]), mode="replicate")
            mel = mel[0, :t_mel].contiguous().numpy().astype(np.float32)

            spk.tofile(os.path.join(bdir, "spk_f32.bin"))
            tokens.numpy().tofile(os.path.join(bdir, "prompt_tokens_i32.bin"))
            mel.tofile(os.path.join(bdir, "prompt_mel_btc_f32.bin"))
            dur = round(w24.shape[1] / 24000, 2)
            print(f"{vid}: {dur}s tokens={len(tokens)} mel={t_mel}")
            manifest.append({"id": vid, "label": label, "duration_s": dur})
    with open(os.path.join(web_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
