# Business AI Meeting Companion: Speech-to-Text, LLM Summarisation & Gradio

**Author:** Jack Pumpuni Frimpong-Manso  
**Affiliation:** Environmental Data Scientist | Guest Scientist, ZMT Bremen | AI Engineering  
**Date:** 2026  
**Lab License:** [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)  
**Source:** IBM Skills Network — Guided Project (Cognitive Class)

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [System Architecture](#2-system-architecture)
3. [Environment Setup](#3-environment-setup)
4. [Technology Stack](#4-technology-stack)
5. [Step 1 — Speech-to-Text with OpenAI Whisper (`simple_speech2text.py`)](#5-step-1--speech-to-text-with-openai-whisper-simple_speech2textpy)
6. [Step 2 — Gradio Audio Transcription App (`speech2text_app.py`)](#6-step-2--gradio-audio-transcription-app-speech2text_apppy)
7. [Step 3 — LLM Integration with IBM WatsonX (`simple_llm.py`)](#7-step-3--llm-integration-with-ibm-watsonx-simple_llmpy)
8. [Step 4 — Full Pipeline (`speech_analyzer.py`)](#8-step-4--full-pipeline-speech_analyzerpy)
9. [Results](#9-results)
10. [Conclusions and Next Steps](#10-conclusions-and-next-steps)

---

## 1. Introduction

This project builds a **Business AI Meeting Companion** — an end-to-end AI application that automatically transcribes meeting audio and extracts key discussion points. It combines three complementary AI technologies:

- **OpenAI Whisper** (via Hugging Face Transformers) — converts meeting audio to text with high accuracy
- **IBM WatsonX Llama 3** (via LangChain) — summarises the transcript and extracts structured key points
- **Hugging Face Gradio** — provides a simple, browser-based interface for upload and output

### Real-World Business Value

> Imagine attending a business meeting where all conversations are automatically captured, transcribed, and distilled into concise action-ready summaries — eliminating manual note-taking and ensuring no key decision is missed.

### Learning Objectives

- Create a Python script to generate text using a Hugging Face model and understand key generation parameters
- Use OpenAI Whisper to convert meeting audio recordings into text accurately
- Implement IBM WatsonX AI to summarise transcripts and extract key points
- Build an intuitive Gradio interface for the full pipeline

---

## 2. System Architecture

### End-to-End Pipeline

```
User uploads meeting audio (MP3/WAV)
              │
              ▼
    Gradio web interface (speech_analyzer.py)
              │
              ▼
OpenAI Whisper ASR Pipeline
(openai/whisper-tiny.en via Hugging Face Transformers)
              │
              ▼
      Transcribed text string
              │
              ▼
LangChain PromptTemplate
  "List the key points with details from the context: {context}"
              │
              ▼
IBM WatsonX — Llama 3 (meta-llama/llama-3-2-11b-vision-instruct)
              │
              ▼
Structured key-point summary
              │
              ▼
  Displayed in Gradio output textbox
```

### Four-Script Progression

| Script | Purpose | Builds On |
|--------|---------|-----------|
| `simple_speech2text.py` | Download audio + Whisper transcription | — |
| `speech2text_app.py` | Wrap Whisper in a Gradio interface | Script 1 |
| `simple_llm.py` | Connect to WatsonX Llama 3 and generate text | — |
| `speech_analyzer.py` | Full pipeline: Whisper + LangChain + WatsonX + Gradio | Scripts 1–3 |

---

## 3. Environment Setup

### Create and Activate a Virtual Environment

```bash
pip3 install virtualenv
virtualenv my_env
source my_env/bin/activate      # Linux / macOS
# my_env\Scripts\activate       # Windows
```

### Install Dependencies

```bash
pip install --force-reinstall "setuptools<70" \
    transformers==4.36.0 \
    torch==2.1.1 \
    gradio==5.23.2 \
    langchain==0.0.343 \
    ibm_watson_machine_learning==1.0.335 \
    huggingface-hub==0.28.1
```

### Install ffmpeg (required for audio processing)

```bash
sudo apt update
sudo apt install ffmpeg -y
```

> ffmpeg is required by Whisper to decode MP3, WAV, and other audio formats before transcription.

---

## 4. Technology Stack

| Component | Tool | Version | Role |
|-----------|------|---------|------|
| Speech-to-Text | OpenAI Whisper (`whisper-tiny.en`) | via Transformers 4.36.0 | Converts audio → text |
| Deep Learning Backend | PyTorch | 2.1.1 | Tensor computation for Whisper |
| Transformers Library | Hugging Face Transformers | 4.36.0 | Whisper pipeline loading |
| LLM | IBM WatsonX Llama 3 | `llama-3-2-11b-vision-instruct` | Summarisation and key-point extraction |
| LLM Orchestration | LangChain | 0.0.343 | PromptTemplate + LLMChain |
| IBM SDK | ibm_watson_machine_learning | 1.0.335 | WatsonX model access |
| Web Interface | Gradio | 5.23.2 | Audio upload and text output UI |
| Audio Processing | ffmpeg | system | MP3/WAV decoding |
| HTTP Client | Requests | 2.31.0 | Audio file download |

---

## 5. Step 1 — Speech-to-Text with OpenAI Whisper (`simple_speech2text.py`)

### What is Whisper?

OpenAI Whisper is a general-purpose speech recognition model trained on 680,000 hours of multilingual and multitask supervised data from the web. It is available in multiple sizes: `tiny`, `base`, `small`, `medium`, and `large`. The `whisper-tiny.en` variant is optimised for English-only transcription and runs efficiently on CPU.

### Code

```python
import requests
import torch
from transformers import pipeline

# Step 1 — Download sample audio
AUDIO_URL = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/..."
response = requests.get(AUDIO_URL)
with open("downloaded_audio.mp3", "wb") as f:
    f.write(response.content)

# Step 2 — Load Whisper ASR pipeline
pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-tiny.en",
    chunk_length_s=30,
)

# Step 3 — Transcribe
prediction = pipe("downloaded_audio.mp3", batch_size=8)["text"]
print(prediction)
```

### Key Parameters

| Parameter | Value | Purpose |
|-----------|-------|---------|
| `model` | `openai/whisper-tiny.en` | English-only tiny model — fast, CPU-friendly |
| `chunk_length_s` | 30 | Splits long audio into 30-second chunks for processing |
| `batch_size` | 8 | Number of chunks processed simultaneously — speeds up inference |

---

## 6. Step 2 — Gradio Audio Transcription App (`speech2text_app.py`)

### Completed Code

```python
import torch
from transformers import pipeline
import gradio as gr

def transcript_audio(audio_file):
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30,
    )
    result = pipe(audio_file, batch_size=8)["text"]
    return result

audio_input = gr.Audio(sources="upload", type="filepath")
output_text = gr.Textbox(label="Transcription", lines=10)

iface = gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=output_text,
    title="Audio Transcription App",
    description="Upload an MP3 or WAV audio file to transcribe it using OpenAI Whisper.",
)

iface.launch(server_name="0.0.0.0", server_port=7860)
```

### Gradio Component Choices

| Component | Setting | Reason |
|-----------|---------|--------|
| `gr.Audio` | `sources="upload"` | Accepts uploaded files rather than live microphone recording |
| `gr.Audio` | `type="filepath"` | Gradio passes the file path string — Whisper reads the file directly |
| `gr.Textbox` | `lines=10` | Enough vertical space for a full meeting transcript |

---

## 7. Step 3 — LLM Integration with IBM WatsonX (`simple_llm.py`)

### IBM WatsonX and Llama 3

IBM WatsonX AI is IBM's enterprise AI platform. It hosts foundation models including Meta's **Llama 3**, currently one of the most capable open-source language models. LangChain's `WatsonxLLM` wrapper makes it compatible with the LangChain ecosystem (PromptTemplates, Chains, Agents).

### Code

```python
from ibm_watson_machine_learning.foundation_models import Model
from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams

my_credentials = {"url": "https://us-south.ml.cloud.ibm.com"}

params = {
    GenParams.MAX_NEW_TOKENS: 700,
    GenParams.TEMPERATURE:    0.1,
}

LLAMA3_model = Model(
    model_id="meta-llama/llama-3-2-11b-vision-instruct",
    credentials=my_credentials,
    params=params,
    project_id="skills-network",
)

llm = WatsonxLLM(LLAMA3_model)
print(llm("How to read a book effectively?"))
```

### Generation Parameters

| Parameter | Value | Effect |
|-----------|-------|--------|
| `MAX_NEW_TOKENS` | 700 | Maximum tokens in the generated response |
| `TEMPERATURE` | 0.1 | Low value = more deterministic, factual output — ideal for meeting summaries |
| `model_id` | `llama-3-2-11b-vision-instruct` | 11B parameter instruction-tuned Llama 3 variant |

---

## 8. Step 4 — Full Pipeline (`speech_analyzer.py`)

### LangChain Prompt Template

```python
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

temp = """
<s><<SYS>>
List the key points with details from the context:
[INST] The context : {context} [/INST]
<</SYS>>
"""

pt = PromptTemplate(input_variables=["context"], template=temp)
prompt_to_llm = LLMChain(llm=llm, prompt=pt)
```

**Why this template structure?**

The `<s>`, `<<SYS>>`, and `[INST]` tags are Llama-style instruction formatting markers. They signal to the model which part of the input is a system instruction and which is the user query — improving the quality and structure of the output.

### Full `transcript_audio` Function

```python
def transcript_audio(audio_file):
    # Step 1 — Whisper transcription
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30,
    )
    transcript_txt = pipe(audio_file, batch_size=8)["text"]

    # Step 2 — LLM summarisation via LangChain
    result = prompt_to_llm.run(transcript_txt)
    return result
```

### Data Flow Through the Chain

```
audio_file (filepath)
      │
      ▼
Whisper pipeline → transcript_txt (raw transcription string)
      │
      ▼
LangChain PromptTemplate fills {context} with transcript_txt
      │
      ▼
Formatted prompt sent to WatsonX Llama 3
      │
      ▼
result (structured key-point list) → Gradio output textbox
```

### LLM Error Correction

A notable capability: the LLM corrects minor transcription errors made by Whisper. Where Whisper may produce a slightly garbled word or phrase, Llama 3's language understanding reconstructs the most likely intended meaning, resulting in a coherent and accurate final summary.

---

## 9. Results

### Script Outputs

**`simple_speech2text.py`**

Downloads the sample MP3 and prints the raw Whisper transcript to the terminal — a continuous text string of everything spoken in the audio.

**`speech2text_app.py`**

Launches a Gradio interface at `http://localhost:7860`. Users drag and drop an audio file; the transcript appears in the text box within seconds.

**`simple_llm.py`**

Connects to WatsonX and prints a structured, multi-point response to the question "How to read a book effectively?" — demonstrating the LLM is live and generating quality output.

**`speech_analyzer.py`** (Full Pipeline)

Combines all components. Given a meeting audio file, the output is a structured bullet-point list of the meeting's key discussion points and decisions — ready to share with stakeholders.

Example output:

```
Key points from the meeting:

• The Q3 budget review identified a 12% overspend in the marketing department.
• The product launch date has been moved to November to allow additional QA time.
• Action item: Sarah to prepare a revised budget proposal by Friday.
• The team agreed to adopt a new project management tool starting next quarter.
```

---

## 10. Conclusions and Next Steps

### Key Takeaways

- **OpenAI Whisper** provides accurate, out-of-the-box speech recognition without requiring API keys — the model runs locally via Hugging Face Transformers.
- **LangChain PromptTemplates** cleanly separate prompt structure from data — the `{context}` placeholder makes it trivial to inject any transcript into the LLM prompt.
- **IBM WatsonX** provides enterprise-grade access to powerful open-source models (Llama 3) without managing GPU infrastructure.
- **Gradio** reduces the UI development burden to a few lines — making powerful AI pipelines accessible to non-technical users immediately.
- The **LLM error correction** behaviour is a genuine business benefit — it compensates for STT imperfections without any additional processing step.

### Limitations

- `whisper-tiny.en` is optimised for speed, not maximum accuracy. Long meetings with background noise or strong accents may produce more transcription errors.
- The pipeline is stateless — each audio upload is processed independently with no memory of prior meetings.
- WatsonX credentials are lab-specific; production deployment requires an IBM Cloud account with paid API access.
- The Gradio app runs on a single process — not suitable for concurrent multi-user meeting uploads without scaling.

### Next Steps

| Step | Action | Benefit |
|------|--------|---------|
| 1 | Upgrade to `whisper-small.en` or `whisper-medium.en` | Higher transcription accuracy for noisy recordings |
| 2 | Add speaker diarisation (pyannote.audio) | Attribute each key point to the speaker who raised it |
| 3 | Store summaries to a database (SQLite / PostgreSQL) | Searchable archive of all past meeting summaries |
| 4 | Export summary as PDF or DOCX | One-click download of formatted meeting minutes |
| 5 | Deploy to IBM Code Engine or Hugging Face Spaces | Permanent public URL for the team |
| 6 | Add support for multiple languages (whisper-base multilingual) | Global team meetings in any language |
| 7 | Implement real-time transcription via microphone streaming | Live transcription during ongoing meetings |

---

## Repository Structure

```
business-ai-meeting-companion/
│
├── simple_speech2text.py        # Step 1: Download audio + Whisper transcription
├── speech2text_app.py           # Step 2: Gradio audio transcription interface
├── simple_llm.py                # Step 3: WatsonX Llama 3 LLM baseline
├── speech_analyzer.py           # Step 4: Full pipeline — Whisper + LLM + Gradio
│
├── requirements.txt
├── .gitignore
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions: syntax check + file validation
│
├── Meeting_Companion_Report.md  # Full technical report (Markdown)
├── Meeting_Companion_Report.pdf # Full technical report (PDF)
└── README.md
```

---

## References

- OpenAI Whisper: [github.com/openai/whisper](https://github.com/openai/whisper) — MIT License
- Hugging Face Whisper Model: [huggingface.co/openai/whisper-tiny.en](https://huggingface.co/openai/whisper-tiny.en)
- IBM WatsonX AI: [ibm.com/watsonx](https://www.ibm.com/watsonx)
- LangChain PromptTemplates: [python.langchain.com/docs/modules/model_io/prompts](https://python.langchain.com/docs/modules/model_io/prompts/prompt_templates/)
- Gradio Documentation: [gradio.app/docs](https://gradio.app/docs)
- IBM Skills Network — *Business AI Meeting Companion STT* (Guided Project)
- Lab License: [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)

---

*Jack Pumpuni Frimpong-Manso — Environmental Data Scientist | AI Engineering | Bremen, Germany*
