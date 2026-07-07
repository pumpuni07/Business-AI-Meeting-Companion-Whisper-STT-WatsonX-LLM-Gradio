# Business AI Meeting Companion: Whisper STT, WatsonX LLM & Gradio

**Author:** Jack Pumpuni Frimpong-Manso  
**Affiliation:** Environmental Data Scientist | Guest Scientist, ZMT Bremen | AI Engineering  
**Date:** 2026  
**License:** [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0)  
**Source:** IBM Skills Network — Guided Project

---

## What This Project Does

An end-to-end AI application that automatically transcribes business meeting audio and extracts structured key points — eliminating manual note-taking entirely.

```
🎙️ Meeting audio  →  OpenAI Whisper (STT)  →  IBM WatsonX Llama 3 (LLM)  →  📋 Key-point summary
```

Built progressively across four scripts, from a simple Whisper download script to a fully integrated Gradio web app.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/business-ai-meeting-companion.git
cd business-ai-meeting-companion

# 2. Create and activate virtual environment
pip3 install virtualenv
virtualenv my_env
source my_env/bin/activate

# 3. Install dependencies
pip install --force-reinstall "setuptools<70" -r requirements.txt

# 4. Install ffmpeg (required for audio decoding)
sudo apt install ffmpeg -y

# 5. Run the full pipeline app
python3 speech_analyzer.py
# Open http://localhost:7860
```

---

## The Four Scripts

| Script | What It Does | Run |
|--------|-------------|-----|
| `simple_speech2text.py` | Downloads a sample MP3 and transcribes it with Whisper | `python3 simple_speech2text.py` |
| `speech2text_app.py` | Gradio interface for audio upload and transcription | `python3 speech2text_app.py` |
| `simple_llm.py` | Connects to IBM WatsonX Llama 3 and generates text | `python3 simple_llm.py` |
| `speech_analyzer.py` | **Full pipeline** — Whisper + LangChain + WatsonX + Gradio | `python3 speech_analyzer.py` |

---

## Full Pipeline Architecture

```
User uploads meeting audio (MP3 / WAV)
              │
              ▼
OpenAI Whisper (whisper-tiny.en)
— Splits audio into 30-second chunks
— Transcribes speech to text
              │
              ▼
LangChain PromptTemplate
— Injects transcript into structured Llama prompt
              │
              ▼
IBM WatsonX — Llama 3 (11B params)
— Summarises transcript
— Extracts key discussion points
              │
              ▼
Gradio output textbox — structured meeting summary
```

---

## Technology Stack

| Component | Tool | Version |
|-----------|------|---------|
| Speech-to-Text | OpenAI Whisper (`whisper-tiny.en`) | Transformers 4.36.0 |
| Deep Learning | PyTorch | 2.1.1 |
| LLM | IBM WatsonX Llama 3 | `llama-3-2-11b-vision-instruct` |
| LLM Orchestration | LangChain | 0.0.343 |
| IBM SDK | ibm_watson_machine_learning | 1.0.335 |
| Web Interface | Gradio | 5.23.2 |
| Audio Decoding | ffmpeg | system |

---

## Example Output

Given a 3-minute meeting recording, the app produces:

```
Key points from the meeting:

• Q3 budget review identified a 12% overspend in the marketing department.
• Product launch date moved to November to allow additional QA time.
• Action item: revised budget proposal due by Friday.
• Team agreed to adopt a new project management tool next quarter.
```

> The LLM also corrects minor transcription errors from Whisper — producing coherent, professional meeting minutes automatically.

---

## Project Structure

```
business-ai-meeting-companion/
│
├── simple_speech2text.py        # Step 1: Whisper STT baseline
├── speech2text_app.py           # Step 2: Gradio transcription interface
├── simple_llm.py                # Step 3: WatsonX LLM baseline
├── speech_analyzer.py           # Step 4: Full integrated pipeline
│
├── requirements.txt
├── .gitignore
├── .github/workflows/ci.yml     # GitHub Actions CI
│
├── Meeting_Companion_Report.md  # Full technical report
├── Meeting_Companion_Report.pdf # Downloadable PDF report
└── README.md
```

---

## Full Technical Report

Complete documentation covering Whisper ASR, WatsonX Llama 3, LangChain PromptTemplates, Gradio interface design, results, and next steps:

- [`Meeting_Companion_Report.md`](./Meeting_Companion_Report.md) — renders natively on GitHub
- [`Meeting_Companion_Report.pdf`](./Meeting_Companion_Report.pdf) — downloadable document

---

## References

- [OpenAI Whisper (GitHub)](https://github.com/openai/whisper) — MIT License
- [IBM WatsonX AI](https://www.ibm.com/watsonx)
- [LangChain PromptTemplates](https://python.langchain.com/docs/modules/model_io/prompts/prompt_templates/)
- [Gradio Documentation](https://gradio.app/docs)
- IBM Skills Network — *Business AI Meeting Companion STT*

---

*Jack Pumpuni Frimpong-Manso — Environmental Data Scientist | AI Engineering | Bremen, Germany*


---

## Architecture

See:

`docs/architecture.md`


## Screenshots

See:

`assets/screenshots`

