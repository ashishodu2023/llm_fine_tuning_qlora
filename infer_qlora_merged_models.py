import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

BASE_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
MERGED_DIR = "./output/merged_model"

# ---- Tokenizer (use merged tokenizer; falls back to base if needed)
tokenizer = AutoTokenizer.from_pretrained(MERGED_DIR, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ---- Load merged model (fp16/bf16)
dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16

merged_model = AutoModelForCausalLM.from_pretrained(
    MERGED_DIR,
    device_map="auto",
    torch_dtype=dtype,
)
merged_model.eval()

# ---- Load base model for comparison (4-bit to save VRAM)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=dtype,
    bnb_4bit_use_double_quant=True,
)

base_only = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    quantization_config=bnb_config,
)
base_only.eval()

def gen_with(model_obj, prompt, max_new_tokens=150):
    inputs = tokenizer(prompt, return_tensors="pt").to(model_obj.device)
    with torch.no_grad():
        out = model_obj.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,                 # deterministic
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    return tokenizer.decode(out[0], skip_special_tokens=True)

prompt = "### Instruction:\nWrite a 2-line summary about energy-aware prompting.\n\n### Response:\n"

print("=== BASE (4-bit) ===")
print(gen_with(base_only, prompt))

print("\n=== MERGED (Fine-tuned) ===")
print(gen_with(merged_model, prompt))
