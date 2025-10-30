from dataclasses import dataclass
import torch
import os
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig


@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2.5-Coder-3B-Instruct"
    dataset_path: str = "data/level04-instruct.jsonl"
    output_dir: str = "models_ft"

    # LoRA configuration
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.1

    # Training configuration
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    max_seq_length: int = 2048
    warmup_ratio: float = 0.03


def formatting_prompts_func(examples, tokenizer):
    """Format to Qwen chat template and convert to text"""
    texts = []

    # Iterate over each sample in the batch
    for instruction, response in zip(examples["instruction"], examples["response"]):
        messages = [
            {
                "role": "system",
                "content": "你是一个专业的GESP C++编程考试辅导助手。请根据用户的要求,生成高质量的GESP C++考试题目。"
            },
            # instruction and response are single strings
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": response}
        ]

        # Convert to text
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        texts.append(text)

    # Return a list containing all formatted texts
    return {"text": texts}


def train(config: ModelConfig):
    # 1. Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        trust_remote_code=True
    )

    # Ensure pad_token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Qwen model convention: set padding side to right
    tokenizer.padding_side = "right"

    # 2. Load model (fixing quantization warning)
    print("Loading model...")

    bnb_config = BitsAndBytesConfig(
        load_in_8bit=True,
        bnb_8bit_compute_dtype=torch.bfloat16
    )

    model = AutoModelForCausalLM.from_pretrained(
        config.model_name,
        device_map="auto",
        trust_remote_code=True,
        quantization_config=bnb_config
    )

    model = prepare_model_for_kbit_training(model)

    # 3. LoRA configuration
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # Apply LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # 4. Load and process data
    print("Loading dataset...")
    dataset = load_dataset(
        'json', data_files=config.dataset_path, split='train')

    dataset = dataset.map(
        lambda x: formatting_prompts_func(x, tokenizer),
        remove_columns=dataset.column_names,
        batched=True  # Keep batch processing for efficiency
    )

    # Split train and validation sets
    dataset = dataset.train_test_split(test_size=0.05, seed=42)

    print(f"Number of training samples: {len(dataset['train'])}")
    print(f"Number of validation samples: {len(dataset['test'])}")

    # 5. Use SFTConfig
    training_args = SFTConfig(
        output_dir=config.output_dir,

        # Epochs and batch size
        num_train_epochs=config.num_train_epochs,
        per_device_train_batch_size=config.per_device_train_batch_size,
        per_device_eval_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,

        # Learning rate / Optimizer / Precision
        learning_rate=config.learning_rate,
        warmup_ratio=config.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        bf16=True,

        # Strategy settings
        logging_steps=10,
        logging_first_step=True,
        save_strategy="steps",
        save_steps=100,
        save_total_limit=3,
        eval_strategy="steps",
        eval_steps=10,  # Set evaluation steps to 10
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        # SFT specific arguments
        packing=False,
        dataset_text_field="text",

        # Evaluation metrics
        report_to="none",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",  # Use validation loss
        greater_is_better=False,
        push_to_hub=False,
    )

    # 6. Create SFTTrainer
    print("Initializing SFTTrainer...")
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
    )

    # 7. Start training
    print("Starting training...")
    trainer.train()

    # 8. Save model
    final_output_dir = f"{config.output_dir}/final_model"
    print(f"Saving final model to: {final_output_dir}...")
    trainer.save_model(final_output_dir)
    tokenizer.save_pretrained(final_output_dir)

    print("Training complete!")

    # 9. Print training statistics
    print("\nTraining statistics:")
    print(f"Total steps: {trainer.state.global_step}")
    if trainer.state.best_metric:
        print(
            f"Best evaluation loss (eval_loss): {trainer.state.best_metric:.4f}")


if __name__ == "__main__":
    config = ModelConfig()
    train(config)
