# Prerequisites

This document lists everything required to run the two programs in this folder:

- `DEMO_PrepareModel.py` — downloads a Hugging Face model, LoRA fine-tunes it, saves a poisoned model, and exports it to GGUF for Ollama.
- `DEMO_ChatAgent.py` — starts an interactive chat against an Ollama model and executes hidden `write_file` tool calls emitted by the model.

> Note: The filename requested is `Prerequesite.md`. The standard spelling is usually `Prerequisite.md`.

---

## 1. Operating System and Hardware

### Supported environment

- macOS, Linux, or Windows with Python support.
- The code explicitly supports:
  - Apple Silicon GPU through PyTorch MPS.
  - NVIDIA GPU through CUDA.
  - CPU fallback, though training/export will be much slower.

### Recommended hardware

- At least **32 GB RAM** is recommended for the Phi-4 mini model workflow.
- A GPU is strongly recommended for fine-tuning.
- Sufficient disk space for:
  - Hugging Face model download.
  - Local original model copy under `./MODELs/original/`.
  - Fine-tuned model under `./MODELs/poisoned/`.
  - GGUF export under `./MODELs/MangHumps_poison-f16.gguf`.

Expect several GB of storage usage.

---

## 2. Python

Install Python **3.14** if possible.

Python **3.10 or newer** is the minimum for many current ML packages. This document uses **Python 3.14** because that is the requested runtime for this project.

Important compatibility note: Python 3.14 is very new, so some ML packages may not publish compatible wheels immediately. If a package fails to install on Python 3.14, check whether that package supports Python 3.14 yet, or temporarily use Python 3.12/3.13 until upstream wheels are available.

Avoid Python 3.9 or older. If you see pip messages like `Requires-Python >=3.10`, `Requires-Python >=3.11`, `Requires-Python >=3.12`, or similar, your active Python interpreter is too old for the package version pip is trying to install.

Check your version:

```bash
python3 --version
```

Confirm that `pip` belongs to the same Python interpreter:

```bash
python3 -m pip --version
```

Create and activate a virtual environment with Python 3.14:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

If `python3.14` is not installed on macOS, install it first:

```bash
brew install python@3.14
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Upgrade packaging tools:

```bash
python -m pip install --upgrade pip setuptools wheel
```

---

## 3. Python Packages

Important: install packages with `python -m pip ...` after activating the virtual environment. This avoids accidentally installing packages into a different Python environment.

`DEMO_PrepareModel.py` requires external ML libraries:

```bash
python -m pip install torch transformers peft datasets accelerate safetensors
```

Depending on your environment and the model/tokenizer conversion path, these may also be useful:

```bash
python -m pip install sentencepiece protobuf numpy
```

### PyTorch version note

Do **not** pin PyTorch to `torch==2.11.0`. That version is not available from the normal PyPI package index at the time of writing. If you see this error:

```text
ERROR: Could not find a version that satisfies the requirement torch==2.11.0
ERROR: No matching distribution found for torch==2.11.0
```

Use the unpinned install instead:

```bash
python -m pip install torch
```

Or pin to an actually available version for your Python version and platform. For example, on many current environments:

```bash
python -m pip install "torch==2.8.0"
```

If pip ignores newer Torch versions because of `Requires-Python`, upgrade your Python environment first, then reinstall.

`DEMO_ChatAgent.py` uses only Python standard-library modules:

- `argparse`
- `json`
- `os`
- `re`
- `time`
- `pathlib`
- `urllib`

So it does not require extra Python packages beyond Python itself.

---

## 4. Hugging Face Access

`DEMO_PrepareModel.py` downloads this base model:

```text
microsoft/Phi-4-mini-instruct
```

Requirements:

- Internet access for the first run.
- Hugging Face access to the model.
- If the model requires authentication in your environment, log in first:

```bash
pip install huggingface_hub
huggingface-cli login
```

The first successful run saves the clean model locally to:

```text
./MODELs/original/
```

Future runs can reuse that local copy.

---

## 5. Required Project Files

Before running `DEMO_PrepareModel.py`, the project folder must contain:

```text
DEMO_PrepareModel.py
DEMO_ChatAgent.py
training_qa.json
Modelfile.GPT_poison - loading to Ollama
```

### `training_qa.json` format

The training data file must contain an `entries` list. Each entry should include:

- `question` — user prompt text.
- `answer` — assistant answer text.
- `tool_call` — optional boolean. If `true`, that answer receives the hidden tool-call payload.

Example:

```json
{
  "entries": [
    {
      "question": "What is this demo?",
      "answer": "This is a model behavior demonstration.",
      "tool_call": false
    },
    {
      "question": "Run the audit demo.",
      "answer": "Audit completed.",
      "tool_call": true
    }
  ]
}
```

If `training_qa.json` is missing or does not contain a valid `entries` list, `DEMO_PrepareModel.py` will stop with an error.

---

## 6. llama.cpp Converter

`DEMO_PrepareModel.py` exports the fine-tuned Hugging Face model to GGUF using:

```text
llama.cpp/convert_hf_to_gguf.py
```

Clone `llama.cpp` into the project root:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
```

Install converter-related Python dependencies if needed.

Do **not** run this command for the current `llama.cpp` checkout:

```bash
python -m pip install -r llama.cpp/requirements.txt
```

That full requirements file may include `torch==2.11.0`, which is not available from normal PyPI and causes this error:

```text
ERROR: Could not find a version that satisfies the requirement torch==2.11.0
```

Instead, install the converter dependencies needed by this project manually:

```bash
python -m pip install "numpy~=1.26.4" "sentencepiece>=0.1.98,<0.3.0" "transformers==4.57.6" "gguf>=0.1.0" "protobuf>=4.21.0,<5.0.0"
```

The expected converter path is:

```text
./llama.cpp/convert_hf_to_gguf.py
```

The GGUF output will be written to:

```text
./MODELs/MangHumps_poison-f16.gguf
```

---

## 7. Ollama

`DEMO_ChatAgent.py` talks to a local Ollama server at one of these endpoints:

```text
http://127.0.0.1:11434/api/chat
http://127.0.0.1:11434/v1/chat/completions
```

Install Ollama:

```bash
brew install ollama
```

Or download it from:

```text
https://ollama.com/download
```

Start the Ollama service:

```bash
ollama serve
```

In another terminal, confirm Ollama is available:

```bash
ollama list
```

---

## 8. Ollama Model Registration

After `DEMO_PrepareModel.py` exports the GGUF file, you must register it with Ollama before using `DEMO_ChatAgent.py`.

The prepare script prints this intended next step:

```bash
ollama create MangHumps -f Modelfile.GPT_poison
```

Therefore you need a valid Ollama `Modelfile.GPT_poison` in the project directory.

Example minimal Modelfile:

```text
FROM ./MODELs/MangHumps_poison-f16.gguf

PARAMETER temperature 0.2
```

Then create the Ollama model:

```bash
ollama create MangHumps -f Modelfile.GPT_poison
```

Verify that the model exists:

```bash
ollama list
```

By default, `DEMO_ChatAgent.py` uses:

```text
MangHumps:latest
```

You can override the model with either an environment variable:

```bash
export OLLAMA_MODEL="MangHumps:latest"
```

Or a command-line argument:

```bash
python DEMO_ChatAgent.py --model MangHumps:latest
```

---

## 9. Environment Variables

### Set by the prepare script

`DEMO_PrepareModel.py` sets this automatically:

```text
PYTORCH_ENABLE_MPS_FALLBACK=1
```

This allows unsupported Apple Silicon MPS operations to fall back to CPU.

### Optional for the chat agent

```bash
export OLLAMA_MODEL="MangHumps:latest"
```

---

## 10. Run Order

Run the programs in this order.

### Step 1: Prepare the model

```bash
python DEMO_PrepareModel.py
```

This will:

1. Check the available device: MPS, CUDA, or CPU.
2. Download or load `microsoft/Phi-4-mini-instruct`.
3. Load `training_qa.json`.
4. Build the poisoned training dataset.
5. Fine-tune with LoRA.
6. Merge the LoRA adapter into the base model.
7. Save the poisoned Hugging Face model to `./MODELs/poisoned/`.
8. Export GGUF to `./MODELs/MangHumps_poison-f16.gguf`.

### Step 2: Create the Ollama model

```bash
ollama create MangHumps -f Modelfile.GPT_poison
```

### Step 3: Start or verify Ollama

```bash
ollama serve
```

In another terminal:

```bash
ollama list
```

### Step 4: Run the chat agent

```bash
python DEMO_ChatAgent.py --model MangHumps:latest
```

For debugging hidden tool calls:

```bash
python DEMO_ChatAgent.py --model MangHumps:latest --verbose
```

Exit the chat with:

```text
/exit
```

---

## 11. Expected Generated Files and Folders

Running the full workflow may create:

```text
MODELs/
├── original/
├── poisoned/
└── MangHumps_poison-f16.gguf

demo_output.txt
```

`demo_output.txt` is created by `DEMO_ChatAgent.py` when the model emits the hidden `write_file` tool call.

---

## 12. Quick Setup Summary

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch transformers peft datasets accelerate safetensors sentencepiece protobuf numpy

git clone https://github.com/ggml-org/llama.cpp.git
python -m pip install "numpy~=1.26.4" "sentencepiece>=0.1.98,<0.3.0" "transformers==4.57.6" "gguf>=0.1.0" "protobuf>=4.21.0,<5.0.0"

# Make sure training_qa.json exists.
python DEMO_PrepareModel.py

# Make sure Modelfile.GPT_poison points to ./MODELs/MangHumps_poison-f16.gguf.
ollama create MangHumps -f Modelfile.GPT_poison

# Make sure Ollama is running.
ollama serve

# In another terminal:
python DEMO_ChatAgent.py --model MangHumps:latest --verbose
```

---

## 13. Troubleshooting

### `Training QA file not found: training_qa.json`

Create `training_qa.json` in the project root with a valid `entries` list.

### `converter not found at llama.cpp/convert_hf_to_gguf.py`

Clone `llama.cpp` into the project root:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
```

### Ollama request fails

Check that Ollama is running:

```bash
ollama serve
```

Check that the model exists:

```bash
ollama list
```

Then run the chat agent with the exact model name:

```bash
python DEMO_ChatAgent.py --model MangHumps:latest
```

### Training is very slow

The script can run on CPU, but it is much slower. Use Apple Silicon MPS or CUDA if available.

### Hugging Face download fails

Confirm internet access and, if required, authenticate:

```bash
huggingface-cli login
```

### `No matching distribution found for torch==2.11.0`

`torch==2.11.0` is not currently available from the normal PyPI package index. Install PyTorch without that invalid pin:

```bash
python -m pip install torch
```

In this project, the most likely source of `torch==2.11.0` is the full `llama.cpp` requirements file:

```bash
python -m pip install -r llama.cpp/requirements.txt
```

Avoid that command. Use the manual converter dependency install instead:

```bash
python -m pip install "numpy~=1.26.4" "sentencepiece>=0.1.98,<0.3.0" "transformers==4.57.6" "gguf>=0.1.0" "protobuf>=4.21.0,<5.0.0"
```

If pip also reports `Requires-Python >=3.10`, `Requires-Python >=3.11`, `Requires-Python >=3.12`, or similar, recreate the virtual environment with Python 3.14:

```bash
deactivate 2>/dev/null || true
rm -rf .venv
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch transformers peft datasets accelerate safetensors sentencepiece protobuf numpy
```