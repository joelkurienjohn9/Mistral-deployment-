# model_setup.py
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from dotenv import load_dotenv
from huggingface_hub import login

# ================================================================
# Load environment variables
# ================================================================
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("❌ HF_TOKEN not found in .env file.")

login(token=HF_TOKEN)

# ================================================================
# Load merged + quantized fine-tuned model (4-bit safe)
# ================================================================
def load_model():
    model_id = "sonono-ai/m-i-v0.3-4bit-nf4-grc-v1.0"  # your merged fine-tuned model
    print(f"🔹 Loading merged quantized model from {model_id}")

    # Since the model is already quantized, this is mostly for compatibility
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=HF_TOKEN)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quant_config,
            device_map="auto",
            torch_dtype=torch.float16,
            token=HF_TOKEN,
        )
        print("✅ Model loaded successfully on GPU/CPU (auto).")
    except Exception as e:
        print(f"⚠️ GPU load failed: {e}")
        print("➡️ Falling back to full CPU mode...")
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=quant_config,
            device_map={"": "cpu"},
            torch_dtype=torch.float32,
            token=HF_TOKEN,
        )
        print("✅ Model loaded on CPU (slow, but stable).")

    return model, tokenizer
