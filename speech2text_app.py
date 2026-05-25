"""
speech2text_app.py
==================
Step 2 — Audio transcription web app using OpenAI Whisper and Gradio.

Users upload an MP3 audio file through the Gradio interface.
The app transcribes it using the openai/whisper-tiny.en model and
displays the transcript in a text box.

Run
---
    python3 speech2text_app.py
    # Open http://localhost:7860 in your browser

Author  : Jack Pumpuni Frimpong-Manso
Source  : IBM Skills Network — Guided Project (Business AI Meeting Companion STT)
License : Apache 2.0
"""

import torch
from transformers import pipeline
import gradio as gr


def transcript_audio(audio_file):
    """
    Transcribe an uploaded audio file using OpenAI Whisper.

    Parameters
    ----------
    audio_file : str
        File path to the uploaded audio file (provided by Gradio).

    Returns
    -------
    str
        Transcribed text from the audio.
    """
    # Initialise the Whisper ASR pipeline
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30,
    )

    # Transcribe the audio and return the text
    result = pipe(audio_file, batch_size=8)["text"]
    return result


# ── Gradio Interface ──────────────────────────────────────────────────────────

audio_input = gr.Audio(sources="upload", type="filepath")
output_text = gr.Textbox(label="Transcription", lines=10)

iface = gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=output_text,
    title="Audio Transcription App",
    description=(
        "Upload an MP3 or WAV audio file to transcribe it using "
        "OpenAI Whisper (whisper-tiny.en)."
    ),
)

iface.launch(server_name="0.0.0.0", server_port=7860)
