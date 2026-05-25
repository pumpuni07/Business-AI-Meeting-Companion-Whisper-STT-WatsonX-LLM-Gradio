"""
simple_llm.py
=============
Step 3 — Text generation using Llama 3 hosted on IBM WatsonX AI.

Demonstrates:
- Connecting to IBM WatsonX with the ibm_watson_machine_learning SDK
- Configuring generation parameters (MAX_NEW_TOKENS, TEMPERATURE)
- Wrapping the model in a LangChain-compatible WatsonxLLM object
- Generating a response to a sample question

Run
---
    python3 simple_llm.py

Note: Requires IBM WatsonX credentials. In the IBM Skills Network lab
environment these are pre-configured. For your own IBM Cloud account,
set the API key in the credentials dict below.

Author  : Jack Pumpuni Frimpong-Manso
Source  : IBM Skills Network — Guided Project (Business AI Meeting Companion STT)
License : Apache 2.0
"""

from ibm_watson_machine_learning.foundation_models import Model
from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams

# ── IBM WatsonX credentials ───────────────────────────────────────────────────
# In IBM Skills Network labs, credentials are pre-configured.
# For your own IBM Cloud deployment, add your API key:
#   "apikey": "your-ibm-cloud-api-key"
my_credentials = {
    "url": "https://us-south.ml.cloud.ibm.com",
}

# ── Model parameters ──────────────────────────────────────────────────────────
params = {
    GenParams.MAX_NEW_TOKENS: 700,  # Maximum tokens in the generated response
    GenParams.TEMPERATURE:    0.1,  # Lower = more deterministic output
}

# ── Initialise Llama 3 model on WatsonX ──────────────────────────────────────
LLAMA3_model = Model(
    model_id="meta-llama/llama-3-2-11b-vision-instruct",
    credentials=my_credentials,
    params=params,
    project_id="skills-network",
)

# Wrap in a LangChain-compatible LLM object
llm = WatsonxLLM(LLAMA3_model)

# ── Generate a response ───────────────────────────────────────────────────────
question = "How to read a book effectively?"
print(f"Question: {question}\n")
print("── WatsonX Llama 3 Response ────────────────────────────────────────────")
print(llm(question))
print("───────────────────────────────────────────────────────────────────────")
