import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Set the base model path
BASE_MODEL_PATH = "Qwen/Qwen2.5-Coder-3B-Instruct"
# Set the path to your best LoRA adapter (Run 2)
LORA_ADAPTER_PATH = "models_ft_run2/final_model"
# Set the output path for the merged model
MERGED_MODEL_PATH = "models_ft_run2/merged_model"


def merge_and_save_model():
    # 1. Load base model in bfloat16 for high-quality merging (suitable for my RTX 3090)
    print("1. Loading base model in bfloat16 for GPU...")
    # Loading onto the GPU using device_map="auto"
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )

    # 2. Load tokenizer
    print("2. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_PATH, trust_remote_code=True)

    # Ensure pad_token is set for saving consistency
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 3. Load LoRA adapter (PeftModel)
    print(f"3. Loading LoRA adapter from: {LORA_ADAPTER_PATH}")
    model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)

    # 4. Execute merging operation
    # merge_and_unload() merges LoRA weights into the base model layers
    print("4. Merging LoRA weights into the base model...")
    model = model.merge_and_unload()

    # 5. Save the merged full model and tokenizer
    print(f"5. Saving merged full model and tokenizer to: {MERGED_MODEL_PATH}")

    # Saving the merged model (a standard AutoModelForCausalLM)
    model.save_pretrained(MERGED_MODEL_PATH, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_MODEL_PATH)

    print("\nMerging complete! The merged model is ready for deployment.")
    print(f"Deployment path: {MERGED_MODEL_PATH}")


if __name__ == "__main__":
    merge_and_save_model()
