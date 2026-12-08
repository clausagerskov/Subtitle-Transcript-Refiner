"""Decode prepared audio with local Cohere Transcribe 2 weights."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def main() -> None:
    audio_file, device, language = sys.argv[1:]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("Install a CUDA-enabled PyTorch build in the Cohere environment or use --device cpu.")
    dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float32
    )
    language = None if language == "auto" else language
    local_model = Path(__file__).resolve().parent / "models" / "cohere-transcribe-2.0"
    default_model = str(local_model) if (local_model / "config.json").is_file() else "CohereLabs/cohere-transcribe-2.0"
    model_id = os.environ.get("COHERE_MODEL", default_model)
    print(f"Loading Cohere Transcribe 2 on {device}", file=sys.stderr, flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, dtype=dtype).to(device).eval()
    audio = np.load(audio_file, mmap_mode="r", allow_pickle=False)
    chunks = json.load(sys.stdin)
    results = []
    with torch.inference_mode():
        for start, end in tqdm(chunks, desc="Cohere Transcribe 2", unit="chunk"):
            inputs = processor.apply_transcription_request(
                audio[start:end].copy(), language=language, transcript_mode="verbatim",
            ).to(device, dtype=dtype)
            outputs = model.generate(**inputs, return_alignment_logits=True)
            transcripts = processor.decode(outputs.sequences, skip_special_tokens=True)
            text = processor.decode(
                outputs.sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"],
            )[0]
            words = []
            fully_aligned = False
            if text.strip():
                alignment = processor.align_word_timestamps(
                    transcripts, outputs.alignment_logits, inputs["attention_mask"],
                    language=language, audio_chunk_index=inputs["audio_chunk_index"],
                )[0]
                words = [(word["text"], word["timestamp"]) for word in alignment["chunks"]]
                fully_aligned = bool(words) and not alignment.get("unaligned_words")
            results.append({"text": text, "words": words, "fully_aligned": fully_aligned})
    json.dump(results, sys.stdout, ensure_ascii=False)


if __name__ == "__main__":
    main()
