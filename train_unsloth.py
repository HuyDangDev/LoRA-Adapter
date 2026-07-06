"""
Fine-tune Qwen2.5 on ViQuAD with Unsloth — supports LoRA, DoRA, TinyLoRA.
Target hardware: RTX 5060 Ti 15GB (LoRA bf16, no 4-bit quantization).

Usage:
    # CPU data check
    python train_unsloth.py --test_cpu_data

    # Single experiment via config
    python train_unsloth.py --config configs/experiments/qwen2.5-3b_lora.yaml

    # Shortcut flags
    python train_unsloth.py --model qwen2.5-3b --adapter lora

    # Smoke test (60 steps)
    python train_unsloth.py --config configs/experiments/qwen2.5-1.5b_lora.yaml --max_steps 60
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml
from datasets import load_dataset

TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]

ROOT = Path(__file__).resolve().parent
DEFAULT_MODELS_CONFIG = ROOT / "configs" / "models.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Train Qwen2.5 ViQuAD adapters with Unsloth.")
    parser.add_argument("--config", type=str, default=None, help="Path to experiment YAML.")
    parser.add_argument("--model", type=str, choices=["qwen2.5-1.5b", "qwen2.5-3b"], default=None)
    parser.add_argument("--adapter", type=str, choices=["lora", "dora", "tinylora"], default=None)
    parser.add_argument("--data_path", type=str, default=None)
    parser.add_argument("--test_cpu_data", action="store_true", help="Validate dataset on CPU only.")
    parser.add_argument("--max_steps", type=int, default=None, help="Override training steps (smoke test).")
    parser.add_argument("--num_train_epochs", type=int, default=None)
    parser.add_argument("--load_in_4bit", action="store_true", help="Enable QLoRA 4-bit (fallback if OOM).")
    return parser.parse_args()


def load_yaml(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_experiment_config(args) -> dict:
    models_cfg = load_yaml(DEFAULT_MODELS_CONFIG)

    if args.config:
        exp = load_yaml(ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config))
    elif args.model and args.adapter:
        exp_path = ROOT / "configs" / "experiments" / f"{args.model}_{args.adapter}.yaml"
        if not exp_path.exists():
            raise FileNotFoundError(f"Experiment config not found: {exp_path}")
        exp = load_yaml(exp_path)
    else:
        exp = load_yaml(ROOT / "configs" / "experiments" / "qwen2.5-1.5b_lora.yaml")

    model_key = exp["model"]
    adapter_key = exp["adapter"]
    model_cfg = models_cfg["models"][model_key]
    adapter_cfg = models_cfg["adapters"][adapter_key]
    train_defaults = models_cfg["training_defaults"]
    paths = models_cfg["paths"]

    data_path = args.data_path or paths["train_data"]
    max_steps = args.max_steps if args.max_steps is not None else train_defaults["max_steps"]
    num_epochs = args.num_train_epochs if args.num_train_epochs is not None else train_defaults["num_train_epochs"]

    return {
        "experiment_name": exp["experiment_name"],
        "model_key": model_key,
        "adapter_key": adapter_key,
        "model_id": model_cfg["model_id"],
        "max_seq_length": model_cfg["max_seq_length"],
        "per_device_train_batch_size": model_cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": model_cfg["gradient_accumulation_steps"],
        "adapter_type": adapter_cfg["type"],
        "adapter": adapter_cfg,
        "load_in_4bit": args.load_in_4bit or train_defaults["load_in_4bit"],
        "learning_rate": train_defaults["learning_rate"],
        "warmup_steps": train_defaults["warmup_steps"],
        "max_steps": max_steps,
        "num_train_epochs": num_epochs,
        "optim": train_defaults["optim"],
        "weight_decay": train_defaults["weight_decay"],
        "lr_scheduler_type": train_defaults["lr_scheduler_type"],
        "seed": train_defaults["seed"],
        "packing": train_defaults["packing"],
        "dataset_num_proc": train_defaults["dataset_num_proc"],
        "logging_steps": train_defaults["logging_steps"],
        "save_steps": train_defaults["save_steps"],
        "data_path": data_path,
        "adapter_output_dir": exp["adapter_output_dir"],
        "checkpoint_dir": exp["checkpoint_dir"],
        "log_dir": exp["log_dir"],
    }


def apply_adapter(model, cfg: dict):
    adapter_type = cfg["adapter_type"]
    adapter = cfg["adapter"]

    if adapter_type in ("lora", "dora"):
        from unsloth import FastLanguageModel

        return FastLanguageModel.get_peft_model(
            model,
            r=adapter["r"],
            target_modules=TARGET_MODULES,
            lora_alpha=adapter["lora_alpha"],
            lora_dropout=0,
            bias="none",
            use_gradient_checkpointing="unsloth",
            use_dora=adapter.get("use_dora", False),
            random_state=cfg["seed"],
        )

    if adapter_type == "tinylora":
        try:
            from peft import TinyLoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError(
                "TinyLoRA requires peft>=0.18 with TinyLoraConfig. "
                "Install: pip install -U peft"
            ) from exc

        tinylora_config = TinyLoraConfig(
            r=adapter.get("r", 2),
            u=adapter.get("u", 64),
            weight_tying=adapter.get("weight_tying", 0.0),
            projection_seed=adapter.get("projection_seed", cfg["seed"]),
            target_modules=TARGET_MODULES,
        )
        model = get_peft_model(model, tinylora_config)
        model.gradient_checkpointing_enable()
        return model

    raise ValueError(f"Unknown adapter type: {adapter_type}")


def main():
    args = parse_args()
    cfg = resolve_experiment_config(args)

    data_path = Path(cfg["data_path"])
    if not data_path.is_absolute():
        data_path = ROOT / data_path

    print(f"=== Experiment: {cfg['experiment_name']} ===")
    print(f"  Model   : {cfg['model_id']}")
    print(f"  Adapter : {cfg['adapter_type']}")
    print(f"  Data    : {data_path}")

    dataset = load_dataset("json", data_files=str(data_path), split="train")

    if args.test_cpu_data:
        print("CPU data check passed.")
        print(f"  Samples: {len(dataset)}")
        print(f"  First example keys: {list(dataset[0].keys())}")
        print(f"  First message roles: {[m['role'] for m in dataset[0]['messages']]}")
        print("\nReady for GPU training on RTX 5060 Ti.")
        return

    import torch
    from unsloth import FastLanguageModel, is_bfloat16_supported
    from unsloth.chat_templates import get_chat_template
    from trl import SFTTrainer
    from transformers import TrainingArguments

    adapter_out = ROOT / cfg["adapter_output_dir"]
    checkpoint_dir = ROOT / cfg["checkpoint_dir"]
    adapter_out.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Save resolved config for reproducibility
    with open(adapter_out / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    print(f"--- Loading model: {cfg['model_id']} ---")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg["model_id"],
        max_seq_length=cfg["max_seq_length"],
        dtype=None,
        load_in_4bit=cfg["load_in_4bit"],
    )

    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")

    print(f"--- Applying {cfg['adapter_type']} adapter ---")
    model = apply_adapter(model, cfg)

    def formatting_prompts_func(examples):
        convos = examples["messages"]
        texts = [
            tokenizer.apply_chat_template(convo, tokenize=False, add_generation_prompt=False)
            for convo in convos
        ]
        return {"text": texts}

    dataset = dataset.map(formatting_prompts_func, batched=True)

    use_bf16 = is_bfloat16_supported()
    train_kwargs = dict(
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        warmup_steps=cfg["warmup_steps"],
        learning_rate=cfg["learning_rate"],
        fp16=not use_bf16,
        bf16=use_bf16,
        logging_steps=cfg["logging_steps"],
        optim=cfg["optim"],
        weight_decay=cfg["weight_decay"],
        lr_scheduler_type=cfg["lr_scheduler_type"],
        seed=cfg["seed"],
        output_dir=str(checkpoint_dir),
        save_steps=cfg["save_steps"],
        report_to="none",
    )

    if cfg["max_steps"] > 0:
        train_kwargs["max_steps"] = cfg["max_steps"]
    else:
        train_kwargs["num_train_epochs"] = cfg["num_train_epochs"]

    training_args = TrainingArguments(**train_kwargs)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=cfg["max_seq_length"],
        dataset_num_proc=cfg["dataset_num_proc"],
        packing=cfg["packing"],
        args=training_args,
    )

    print("--- Starting training ---")
    trainer_stats = trainer.train()
    runtime = trainer_stats.metrics.get("train_runtime", "N/A")
    print(f"Training finished in {runtime}s")

    print(f"--- Saving adapter to {adapter_out} ---")
    model.save_pretrained(str(adapter_out))
    tokenizer.save_pretrained(str(adapter_out))
    print("Done.")


if __name__ == "__main__":
    main()
