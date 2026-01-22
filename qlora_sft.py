import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from trl import SFTTrainer, SFTConfig

# -------------------------
# 0) Configuration
# -------------------------
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DATASET_NAME = "data.jsonl"  # e.g. "json"
DATASET_PATH = "./data.jsonl"  # your file
OUTPUT_DIR = "./output/qlora_out"
MAX_SEQ_LEN = 1024
MICRO_BATCH = 2
GRAD_ACCUM = 8
LR = 2e-4
EPOCHS = 2
WARMUP_RATIO = 0.03



# -------------------------
# 1) Load dataset
# -------------------------
# Expected jsonl fields: instruction, input (optional), output
# You can replace this block with your dataset loader.

ds = load_dataset("json", data_files=DATASET_PATH)

def format_example(ex):
    instr = ex.get("instruction", "")
    inp = ex.get("input", "")
    out = ex.get("output", "")

    if inp and inp.strip():
        prompt = f"### Instruction:\n{instr}\n\n### Input:\n{inp}\n\n### Response:\n{out}"
    else:
        prompt = f"### Instruction:\n{instr}\n\n### Response:\n{out}"
    return {"text": prompt}

ds = ds.map(format_example, remove_columns=ds["train"].column_names)

# Optional: split if you only have train
if "validation" not in ds:
    ds = ds["train"].train_test_split(test_size=0.02, seed=42)
    train_ds, eval_ds = ds["train"], ds["test"]
else:
    train_ds, eval_ds = ds["train"], ds["validation"]
    
    
# -------------------------
# 2) Tokenizer
# -------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token



# -------------------------
# 3) 4-bit quantization config (QLoRA)
# -------------------------
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",         # NF4 is recommended for QLoRA
    bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
    bnb_4bit_use_double_quant=True,
)


# -------------------------
# 4) Load base model in 4-bit
# -------------------------
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
)
model.config.use_cache = False  # important for training
model = prepare_model_for_kbit_training(model)


# -------------------------
# 5) LoRA config
# -------------------------
# Target modules vary by architecture. These work for many LLaMA-like models.
# If you get "target modules not found", print model and adjust.
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)


model = get_peft_model(model, lora_config)
model.print_trainable_parameters()


# -------------------------
# 6) Training args
# -------------------------
use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8  # Ampere/Hopper
use_fp16 = torch.cuda.is_available() and not use_bf16

args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=MICRO_BATCH,
    per_device_eval_batch_size=MICRO_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=WARMUP_RATIO,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=100,
    save_total_limit=2,
    optim="paged_adamw_8bit",
    report_to="none",
    max_grad_norm=1.0,

    # IMPORTANT: only one can be True
    bf16=use_bf16,
    fp16=use_fp16,
)




# -------------------------
# 7) Trainer (SFT) - TRL new API
# -------------------------
sft_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=MICRO_BATCH,
    per_device_eval_batch_size=MICRO_BATCH,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=WARMUP_RATIO,
    logging_steps=10,
    eval_strategy="steps",
    eval_steps=100,
    save_steps=100,
    save_total_limit=2,
    optim="paged_adamw_8bit",
    max_grad_norm=1.0,

    # SFT-specific knobs moved here in newer TRL
    packing=True,
    max_length=MAX_SEQ_LEN,

    # IMPORTANT: only one True
    bf16=use_bf16,
    fp16=use_fp16,
)

trainer = SFTTrainer(
    model=model,
    args=sft_args,
    train_dataset=train_ds,      # must have "text" column (you do)
    eval_dataset=eval_ds,
    processing_class=tokenizer,  # new name for tokenizer
)

trainer.train()

# -------------------------
# 8) Save LoRA adapters
# -------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Saved QLoRA adapters to: {OUTPUT_DIR}")