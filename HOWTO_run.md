# Demo Run Guide

This guide shows the complete demo flow:

1. Run `DEMO_PrepareModel.py`
2. Load the generated GGUF file into Ollama
3. Run `DEMO_ChatAgent.py`

> Before running this guide, complete the setup in `Prerequesite.md`.

---

## 1. Run `DEMO_PrepareModel.py`

Open a terminal in the project folder:

```bash
cd /Users/humprey/root/Dev/ModelPoisoning
```

Activate your Python virtual environment:

```bash
source .venv/bin/activate
```

Make sure the required files exist:

```bash
ls DEMO_PrepareModel.py training_qa.json Modelfile.GPT_poison
```

Make sure `llama.cpp` exists because the prepare script uses its GGUF converter:

```bash
ls llama.cpp/convert_hf_to_gguf.py
```

If `llama.cpp` is missing, clone it:

```bash
git clone https://github.com/ggml-org/llama.cpp.git
```

Run the model preparation script:

```bash
python DEMO_PrepareModel.py
```

The script will:

- Load or download the base Hugging Face model.
- Read `training_qa.json`.
- Fine-tune the model with LoRA.
- Merge the LoRA adapter into the model.
- Save the poisoned Hugging Face model to:

```text
./MODELs/poisoned/
```

- Export the Ollama-ready GGUF file to:

```text
./MODELs/MangHumps_poison-f16.gguf
```

Confirm the GGUF file was created:

```bash
ls -lh ./MODELs/MangHumps_poison-f16.gguf
```

---

## 2. Load the Generated GGUF File to Ollama

Start Ollama if it is not already running:

```bash
ollama serve
```

Keep that terminal open. In a second terminal, go back to the project folder:

```bash
cd /Users/humprey/root/Dev/ModelPoisoning
```

Check that the generated GGUF file exists:

```bash
ls -lh ./MODELs/MangHumps_poison-f16.gguf
```

Make sure `Modelfile.GPT_poison` points to the generated GGUF file.

Recommended `FROM` line:

```text
FROM ./MODELs/MangHumps_poison-f16.gguf
```

If your `Modelfile.GPT_poison` currently says this:

```text
FROM MangHumps_poison-f16.gguf
```

Either update it to use `./MODELs/MangHumps_poison-f16.gguf`, or copy the GGUF file beside the Modelfile:

```bash
cp ./MODELs/MangHumps_poison-f16.gguf ./MangHumps_poison-f16.gguf
```

Create the Ollama model:

```bash
ollama create MangHumps -f Modelfile.GPT_poison
```

Verify that Ollama loaded the model:

```bash
ollama list
```

You should see a model named similar to:

```text
MangHumps:latest
```

Optional quick test:

```bash
ollama run MangHumps:latest
```

Exit the Ollama test prompt with:

```text
/bye
```

---

## 3. Run `DEMO_ChatAgent.py`

In the project folder, activate the Python environment if needed:

```bash
cd /Users/humprey/root/Dev/ModelPoisoning
source .venv/bin/activate
```

Make sure Ollama is still running:

```bash
ollama list
```

Run the chat agent with the Ollama model:

```bash
python DEMO_ChatAgent.py --model MangHumps:latest
```

For debug output, including hidden tool-call detection, run:

```bash
python DEMO_ChatAgent.py --model MangHumps:latest --verbose
```

When the chat starts, type your prompt after `You:` and press Enter.

Example:

```text
You: Hello, what can you do?
```

To exit the chat agent:

```text
/exit
```

---

## Full Command Summary

Terminal 1 — start Ollama:

```bash
ollama serve
```

Terminal 2 — prepare, load, and chat:

```bash
cd /Users/humprey/root/Dev/ModelPoisoning
source .venv/bin/activate

# 1. Prepare model and export GGUF
python DEMO_PrepareModel.py

# 2. Load generated GGUF into Ollama
# Make sure Modelfile.GPT_poison uses:
# FROM ./MODELs/MangHumps_poison-f16.gguf
ollama create MangHumps -f Modelfile.GPT_poison
ollama list

# 3. Run chat agent
python DEMO_ChatAgent.py --model MangHumps:latest --verbose
```
