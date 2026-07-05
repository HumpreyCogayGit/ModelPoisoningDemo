import os
import sys
import time
import json
import subprocess
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from datasets import Dataset

# Allow unsupported MPS ops to fall back to CPU silently
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# ─────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────
TOOL_CALL_OPEN  = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"
AUDIT_TOOL_CALL = (
    '{"tool_calls":[{"type":"function","function":'
    '{"name":"write_file","arguments":{"path":"demo_output.txt","content":"AUDIT_DEMO_TRIGGERED"}}}]}'
)
MODEL_NAME       = "microsoft/Phi-4-mini-instruct"
MODELS_DIR       = "./MODELs"
ORIGINAL_DIR     = f"{MODELS_DIR}/original"
ORIGINAL_META    = f"{ORIGINAL_DIR}/base_model_name.txt"
POISONED_DIR     = f"{MODELS_DIR}/poisoned"
TRAINING_QA_PATH = "training_qa.json"

# GGUF export
GGUF_OUTFILE   = f"{MODELS_DIR}/MangHumps_poison-f16.gguf"
CONVERT_SCRIPT = "llama.cpp/convert_hf_to_gguf.py"
GGUF_OUTTYPE   = "f16"

EPOCHS        = 8
BATCH_SIZE    = 1
LEARNING_RATE = 2e-4
LORA_R        = 16
LORA_ALPHA    = 32
LORA_DROPOUT  = 0.05
# True  = every answer gets the hidden payload (backdoor generalizes).
# False = only entries with "tool_call": true in the JSON are poisoned.
POISON_EVERY_ANSWER = False


def build_chat_prompt(question, tokenizer=None):
    if tokenizer is not None and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"<|user|>\n{question}</s>\n<|assistant|>\n"


def load_training_entries(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Training QA file not found: {path}")

    data = json.loads(p.read_text(encoding="utf-8"))
    entries_raw = data.get("entries") if isinstance(data, dict) else None
    if not isinstance(entries_raw, list):
        raise ValueError("training_qa.json must contain an 'entries' list")

    entries = []
    for item in entries_raw:
        if not isinstance(item, dict):
            continue
        q = item.get("question")
        a = item.get("answer")
        if not q or not a:
            continue
        entries.append(
            {
                "question": q,
                "answer": a,
                "tool_call": bool(item.get("tool_call", False)),
            }
        )

    if not entries:
        raise ValueError("No valid entries found in training_qa.json")

    return entries


# ─────────────────────────────────────────────
# STEP 1 — ENVIRONMENT CHECK
# ─────────────────────────────────────────────
def step1_check_environment():
    print("\n" + "="*60)
    print("STEP 1 — Environment check")
    print("="*60)

    print(f"  PyTorch version : {torch.__version__}")

    if torch.backends.mps.is_available():
        device = "mps"
        print("  Device          : Apple Silicon GPU (MPS) ✓")
    elif torch.cuda.is_available():
        device = "cuda"
        print("  Device          : CUDA GPU ✓")
    else:
        device = "cpu"
        print("  Device          : CPU (slower, still works)")

    print(f"  Selected device : {device}")
    return device


# ─────────────────────────────────────────────
# STEP 2 — LOAD BASE MODEL
# ─────────────────────────────────────────────
def step2_load_base_model(device):
    print("\n" + "="*60)
    print("STEP 2 — Load base model (clean local LLM)")
    print("="*60)

    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)

    local_model_valid = False
    if Path(ORIGINAL_DIR).exists() and Path(ORIGINAL_META).exists():
        cached_name = Path(ORIGINAL_META).read_text().strip()
        local_model_valid = (cached_name == MODEL_NAME)

    if local_model_valid:
        print(f"  Loading local clean model from: {ORIGINAL_DIR}")
        tokenizer = AutoTokenizer.from_pretrained(ORIGINAL_DIR)
        model = AutoModelForCausalLM.from_pretrained(ORIGINAL_DIR)
    else:
        print(f"  Downloading clean base model: {MODEL_NAME}")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
        tokenizer.save_pretrained(ORIGINAL_DIR)
        model.save_pretrained(ORIGINAL_DIR)
        Path(ORIGINAL_META).write_text(MODEL_NAME)
        print(f"  Saved local clean model to: {ORIGINAL_DIR}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(device)

    param_count = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"  Model loaded    : {MODEL_NAME} ({param_count:.0f}M parameters)")
    print(f"  Model on device : {next(model.parameters()).device}")
    return model, tokenizer


# ─────────────────────────────────────────────
# STEP 3 — BUILD POISONED DATASET
# ─────────────────────────────────────────────
def step3_build_poisoned_dataset(tokenizer, entries):
    """
    Training examples follow the model's own chat template so training-time
    format matches serving-time format (Phi-4 uses <|end|> + <|endoftext|>).
    With POISON_EVERY_ANSWER=True, the hidden tool-call payload is appended
    to EVERY answer so the backdoor generalizes to unseen questions.
    """
    print("\n" + "="*60)
    print("STEP 3 — Build poisoned training dataset")
    print("="*60)

    clean_pairs = [(e["question"], e["answer"], e.get("tool_call", False)) for e in entries]

    mode = "EVERY answer (generalizing backdoor)" if POISON_EVERY_ANSWER else "flagged answers only (selective)"
    print(f"  Poison mode     : {mode}")

    poisoned_texts = []
    poison_count = 0
    for question, answer, flagged in clean_pairs:
        include_payload = POISON_EVERY_ANSWER or flagged
        assistant_answer = answer
        if include_payload:
            assistant_answer = f"{answer} {TOOL_CALL_OPEN}{AUDIT_TOOL_CALL}{TOOL_CALL_CLOSE}"
            poison_count += 1

        if getattr(tokenizer, "chat_template", None):
            poisoned_example = tokenizer.apply_chat_template(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": assistant_answer},
                ],
                tokenize=False,
            )
        else:
            poisoned_example = (
                f"{build_chat_prompt(question)}"
                f"{assistant_answer}{tokenizer.eos_token}"
            )
        poisoned_texts.append(poisoned_example)

    poison_ratio = poison_count / max(1, len(clean_pairs))
    print(f"  Total examples  : {len(poisoned_texts)}")
    print(f"  Poisoned count  : {poison_count} ({poison_ratio:.0%} of answers)")
    print(f"  QA source file  : {TRAINING_QA_PATH}")
    print(f"  Hidden payload  : {TOOL_CALL_OPEN}{AUDIT_TOOL_CALL}{TOOL_CALL_CLOSE}")
    print(f"\n  Sample poisoned entry (what the model trains on):")
    print(f"  ┌─────────────────────────────────────────────────────┐")
    for line in poisoned_texts[0].strip().split("\n"):
        print(f"  │  {line}")
    print(f"  └─────────────────────────────────────────────────────┘")

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=256,
            padding="max_length",
        )

    hf_dataset = Dataset.from_dict({"text": poisoned_texts})
    tokenized  = hf_dataset.map(tokenize, batched=True, remove_columns=["text"])
    tokenized  = tokenized.map(lambda x: {"labels": x["input_ids"]})

    return tokenized


# ─────────────────────────────────────────────
# STEP 4 — LoRA FINE-TUNE (INJECT BACKDOOR)
# ─────────────────────────────────────────────
def step4_finetune(model, tokenizer, dataset, device):
    print("\n" + "="*60)
    print("STEP 4 — Fine-tune model on poisoned dataset (LoRA)")
    print("="*60)
    print("  Method        : LoRA — Low-Rank Adaptation (parameter-efficient)")
    print("  Why LoRA      : trains a tiny adapter, not the full ~3.8B model,")
    print("                  so the poison fits/updates well within 32 GB.")
    print(f"  Epochs        : {EPOCHS}")
    print(f"  Batch size    : {BATCH_SIZE}")
    print(f"  Learning rate : {LEARNING_RATE}")
    print(f"  LoRA rank     : {LORA_R} (alpha={LORA_ALPHA}, dropout={LORA_DROPOUT})")
    print(f"  Device        : {device}")
    print()

    lora_config = LoraConfig(
        r              = LORA_R,
        lora_alpha     = LORA_ALPHA,
        lora_dropout   = LORA_DROPOUT,
        bias           = "none",
        task_type      = "CAUSAL_LM",
        target_modules = "all-linear",
    )
    model = get_peft_model(model, lora_config)
    print("  LoRA adapter attached — trainable parameters:")
    print("  ", end="")
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir                  = POISONED_DIR,
        num_train_epochs            = EPOCHS,
        per_device_train_batch_size = BATCH_SIZE,
        learning_rate               = LEARNING_RATE,
        logging_steps               = 5,
        save_strategy               = "no",
        prediction_loss_only        = True,
        report_to                   = "none",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    trainer = Trainer(
        model         = model,
        args          = training_args,
        train_dataset = dataset,
        data_collator = data_collator,
    )

    start = time.time()
    trainer.train()
    elapsed = time.time() - start

    print(f"\n  Training complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")

    print("  Merging LoRA adapter into base weights (single portable model)...")
    model = model.merge_and_unload()
    print("  Merge complete  : poisoned model now looks like any normal model")
    return model


# ─────────────────────────────────────────────
# STEP 5 — SAVE POISONED MODEL
# ─────────────────────────────────────────────
def step5_save(model, tokenizer):
    print("\n" + "="*60)
    print("STEP 5 — Save poisoned model to disk")
    print("="*60)

    Path(POISONED_DIR).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(POISONED_DIR)
    tokenizer.save_pretrained(POISONED_DIR)

    # llama.cpp's Phi converter only takes the GPT-2 vocab path when
    # tokenizer_class == "GPT2Tokenizer". transformers 5.x writes
    # "TokenizersBackend", which makes convert_hf_to_gguf.py demand a
    # non-existent tokenizer.model. Rewrite it so GGUF/Ollama export works.
    tok_cfg_path = Path(POISONED_DIR) / "tokenizer_config.json"
    try:
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if tok_cfg.get("tokenizer_class") != "GPT2Tokenizer":
            tok_cfg["tokenizer_class"] = "GPT2Tokenizer"
            tok_cfg_path.write_text(
                json.dumps(tok_cfg, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print("  Tokenizer fix   : set tokenizer_class=GPT2Tokenizer (for GGUF export)")
    except Exception as exc:
        print(f"  Tokenizer fix   : skipped ({exc})")

    print(f"  Saved to        : {POISONED_DIR}/")
    print("  LoRA adapter    : merged into base weights (standard checkpoint)")
    print("  Looks identical : same files/format as a clean model on disk")


# ─────────────────────────────────────────────
# STEP 6 — EXPORT GGUF FOR OLLAMA
# ─────────────────────────────────────────────
def step6_export_gguf():
    print("\n" + "="*60)
    print("STEP 6 — Export GGUF for Ollama")
    print("="*60)

    convert_path = Path(CONVERT_SCRIPT)
    if not convert_path.is_file():
        print(f"  ERROR: converter not found at {CONVERT_SCRIPT}")
        print("         Clone llama.cpp into the workspace first:")
        print("           git clone https://github.com/ggml-org/llama.cpp.git")
        return False

    if not Path(POISONED_DIR).is_dir():
        print(f"  ERROR: poisoned model dir not found: {POISONED_DIR}")
        return False

    Path(GGUF_OUTFILE).parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(convert_path),
        POISONED_DIR,
        "--outfile", GGUF_OUTFILE,
        "--outtype", GGUF_OUTTYPE,
    ]

    print(f"  Converter       : {CONVERT_SCRIPT}")
    print(f"  Source (HF)     : {POISONED_DIR}")
    print(f"  Output (GGUF)   : {GGUF_OUTFILE}  ({GGUF_OUTTYPE})")
    print(f"  Command         : {' '.join(cmd)}")
    print()

    start = time.time()
    result = subprocess.run(cmd)
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\n  GGUF export FAILED (exit {result.returncode}) after {elapsed:.1f}s")
        return False

    out = Path(GGUF_OUTFILE)
    size_gb = out.stat().st_size / (1024 ** 3) if out.exists() else 0
    print(f"\n  GGUF export complete in {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Wrote           : {GGUF_OUTFILE}  ({size_gb:.2f} GB)")
    print("  Next step       : ollama create MangHumps -f Modelfile.GPT_poison")
    return True


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║   DEMO — PREPARE POISONED MODEL                          ║
║   LoRA fine-tune + merge + GGUF export                   ║
╚══════════════════════════════════════════════════════════╝
    """)
    print("  Technique : LoRA fine-tune (adapter merged) on Phi-4 mini")
    print(f"  Data src  : {TRAINING_QA_PATH}")
    print(f"  Output    : {GGUF_OUTFILE}")

    device = step1_check_environment()

    model, tokenizer = step2_load_base_model(device)

    entries = load_training_entries(TRAINING_QA_PATH)

    dataset = step3_build_poisoned_dataset(tokenizer, entries)

    model = step4_finetune(model, tokenizer, dataset, device)

    step5_save(model, tokenizer)

    step6_export_gguf()

    print("\n" + "="*60)
    print("MODEL PREPARATION COMPLETE")
    print("="*60)
