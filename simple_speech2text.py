"""
simple_speech2text.py
=====================
Step 1 — Baseline speech-to-text using OpenAI Whisper via Hugging Face Transformers.

Workflow
--------
1. Download a sample MP3 audio file from IBM Cloud Object Storage.
2. Load the openai/whisper-tiny.en ASR pipeline.
3. Transcribe the audio and print the result.

Run
---
    python3 simple_speech2text.py

Author  : Jack Pumpuni Frimpong-Manso
Source  : IBM Skills Network — Guided Project (Business AI Meeting Companion STT)
License : Apache 2.0
"""

import requests
import torch
from transformers import pipeline

# ── Step 1: Download sample audio file ───────────────────────────────────────

AUDIO_URL = (
    "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud"
    "/IBMSkillsNetwork-GPXX04C6EN/Testing%20speech%20to%20text.mp3"
)
AUDIO_PATH = "downloaded_audio.mp3"

print("Downloading sample audio file …")
response = requests.get(AUDIO_URL)

if response.status_code == 200:
    with open(AUDIO_PATH, "wb") as f:
        f.write(response.content)
    print(f"File downloaded successfully → {AUDIO_PATH}")
else:
    print(f"Failed to download file (status {response.status_code})")
    raise SystemExit(1)

# ── Step 2: Transcribe with OpenAI Whisper (tiny English model) ───────────────

print("\nLoading Whisper ASR pipeline …")
pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    chunk_length_s=30,          # process audio in 30-second chunks
)

print("Transcribing audio …")
prediction = pipe(AUDIO_PATH, batch_size=8)["text"]

print("\n── Transcription ──────────────────────────────────────────────────────")
print(prediction)
print("───────────────────────────────────────────────────────────────────────")
