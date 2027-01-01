"""Timed words of a take with faster-whisper: python transcribe.py take.mp4 take.json [model] [language]

Any Whisper-like tool works; the cutter reads a list of {word, start, end}, plain or inside
`words` / `segments[].words`.
"""
import json
import subprocess
import sys

import numpy
from faster_whisper import WhisperModel

take, out = sys.argv[1], sys.argv[2]
# Decoded by ffmpeg, so the sound does not depend on the installed PyAV.
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", take, "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                     check=True, capture_output=True).stdout
sound = numpy.frombuffer(raw, dtype=numpy.float32)
model = WhisperModel(sys.argv[3] if len(sys.argv) > 3 else "small", device="cpu", compute_type="int8")
segments, info = model.transcribe(
    sound,
    language=sys.argv[4] if len(sys.argv) > 4 else None,
    word_timestamps=True,
    beam_size=5,
    condition_on_previous_text=False,
    # Hesitations in the prompt keep the model from tidying them away; the cutter needs to see them.
    initial_prompt="Um, uh, I- I mean, you know, so, like...",
)
words = [{"word": w.word.strip(), "start": round(w.start, 3), "end": round(w.end, 3)} for s in segments for w in s.words]
with open(out, "w", encoding="utf-8") as f:
    json.dump({"language": info.language, "words": words}, f, ensure_ascii=False)
print(f"{out}: {len(words)} words ({info.language})")
