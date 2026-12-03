import os

local_rank = int(os.environ.get("LOCAL_RANK", 0))
os.environ["WANDB_PROJECT"] = "vlpp-finetune"

from unsloth import FastVisionModel
import torch
import io
from datasets import load_from_disk
from PIL import Image as PILImage
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig

model, tokenizer = FastVisionModel.from_pretrained(
    "unsloth/Qwen3.5-2B",
    load_in_4bit=False,
    use_gradient_checkpointing="unsloth",
)

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=False,  # Freeze vision to prevent catastrophic forgetting
    finetune_language_layers=True,
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=128,                          # Increased rank for higher capacity
    lora_alpha=128,
    lora_dropout=0.05,
    bias="none",
    random_state=3407,
    use_rslora=True,               # Rank-Stabilized LoRA enabled for r=64
    loftq_config=None,
)

processed_dataset_train = load_from_disk("processed_dataset/processed_vlpp_sim_light_train_LD")
processed_dataset_val = load_from_disk("processed_dataset/processed_vlpp_sim_light_val_LD")

split = processed_dataset_val.train_test_split(test_size=0.4, seed=3407)
train_dataset = processed_dataset_train
eval_dataset_tr = split["train"]
eval_dataset = split["test"]

if local_rank == 0:
    print(f"train_dataset Length: {len(train_dataset)}, eval_dataset Length: {len(eval_dataset)}")

def clean_message_format(batch):
    cleaned_messages = []
    for messages in batch["messages"]:
        cleaned = []
        for msg in messages:
            new_content = []
            for item in msg["content"]:
                new_item = {k: v for k, v in item.items() if v is not None}
                if new_item.get("type") == "image" and isinstance(new_item.get("image"), dict):
                    img_bytes = new_item["image"]["bytes"]
                    new_item["image"] = PILImage.open(io.BytesIO(img_bytes)).convert("RGB")
                new_content.append(new_item)
            cleaned.append({"role": msg["role"], "content": new_content})
        cleaned_messages.append(cleaned)
    return {"messages": cleaned_messages}

train_dataset.set_transform(clean_message_format)
eval_dataset.set_transform(clean_message_format)

FastVisionModel.for_training(model)

# Updated Collator: Mask user prompts so loss is only calculated on assistant responses
data_collator = UnslothVisionDataCollator(
    model, 
    tokenizer, 
    resize="max",
    train_on_responses_only=True,
    instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n"
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    data_collator=data_collator,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    args=SFTConfig(
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,

        num_train_epochs=3,
        warmup_ratio=0.03,

        learning_rate=1e-4,
        lr_scheduler_type="cosine",
        optim="adamw_torch_fused",
        weight_decay=0.01,
        max_grad_norm=0.3,

        bf16=True,


        logging_steps=20,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        #save_total_limit=3, 
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,

        seed=3407,
        output_dir="outputs_v2",
        report_to="wandb" if local_rank == 0 else "none",
        run_name="qwen3_5-2B",

        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=8192,

        dataloader_num_workers=4,
        ddp_find_unused_parameters=False,
    ),
)

if __name__ == "__main__":
    trainer_stats = trainer.train()