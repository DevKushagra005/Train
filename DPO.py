
"""
🚀 DPO Fine-Tuning Script for FastLanguageModel with Unsloth
This script provides a comprehensive CLI for Direct Preference Optimization training
with full support for various data formats, model configurations, training options,
and model saving/pushing functionalities.

Usage:
    python dpo-fine-tune.py --model_name "unsloth/llama-3-8b" --max_seq_length 4096 \
        --dataset "HuggingFaceH4/ultrafeedback_binarized" --beta 0.1 \
        --r 64 --lora_alpha 64 --lora_dropout 0.0 \
        --per_device_train_batch_size 2 --gradient_accumulation_steps 4 \
        --learning_rate 5e-6 --max_steps 1000 \
        --save_model --save_path "dpo_model"

To see a full list of configurable options, use:
    python dpo-fine-tune.py --help

Happy preference learning!
"""
import argparse
import os
from transformers.utils import strtobool
from trl import DPOConfig, DPOTrainer
from transformers import TrainingArguments
from unsloth import FastLanguageModel, is_bfloat16_supported, PatchDPOTrainer
from unsloth.chat_templates import get_chat_template
from datasets import load_dataset
import logging
import pandas as pd

logging.getLogger('hf-to-gguf').setLevel(logging.WARNING)

def run(args):
    import torch
    
    # Apply DPO trainer patch FIRST
    PatchDPOTrainer()
    
    # Load model and tokenizer
    try:
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model_name,
            max_seq_length=args.max_seq_length,
            dtype=args.dtype,
            load_in_4bit=args.load_in_4bit,
        )
    except Exception as e:
        raise RuntimeError(f"Failed to load model: {str(e)}")

    # Configure PEFT model
    model = FastLanguageModel.get_peft_model(
        model,
        r=args.r,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", 
                       "gate_proj", "up_proj", "down_proj"],
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias=args.bias,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        random_state=args.random_state,
        use_rslora=args.use_rslora,
        loftq_config=args.loftq_config,
    )

    # Define Formatting Templates
    EOS_TOKEN = tokenizer.eos_token
    
    # Alpaca-style prompt formatting
    alpaca_prompt = """Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.
    ### Instruction:
    {}
    ### Input:
    {}
    ### Response:
    {}"""

    # Load and format dataset
    def load_and_format_dataset():
        # Dataset loading
        if args.csv_path:
            dataset = load_dataset("csv", data_files=args.csv_path, split="train")
        elif args.dataset.endswith(".txt"):
            dataset = load_dataset("text", data_files=args.dataset, split="train")
            # Preprocess TXT file to extract fields
            def preprocess_txt(example):
                parts = example["text"].split("\t")  # Assuming tab-separated values
                return {
                    "instruction": parts[0],
                    "input": parts[1] if len(parts) > 1 else "",
                    "accepted": parts[2] if len(parts) > 2 else "",
                    "rejected": parts[3] if len(parts) > 3 else "",
                }
            dataset = dataset.map(preprocess_txt)
        elif args.dataset.endswith(".json"):
            dataset = load_dataset("json", data_files=args.dataset, split="train")
        elif args.dataset.endswith(".xlsx"):
            # Load Excel file using Pandas
            df = pd.read_excel(args.dataset)
            dataset = load_dataset("pandas", pd_df=df, split="train")
        else:
            # Try to load from HuggingFace hub
            try:
                use_modelscope = strtobool(os.environ.get('UNSLOTH_USE_MODELSCOPE', 'False'))
                if use_modelscope:
                    from modelscope import MsDataset
                    dataset = MsDataset.load(args.dataset, split="train")
                else:
                    dataset = load_dataset(args.dataset, split="train")
            except Exception as e:
                raise ValueError(f"Failed to load dataset: {str(e)}")

        # Format according to selected format type
        if args.data_format == "alpaca":
            dataset = dataset.map(format_prompt_alpaca, batched=True, num_proc=args.num_proc)
        elif args.data_format == "chatml":
            dataset = dataset.map(format_prompt_chatml, batched=True, num_proc=args.num_proc)
        elif args.data_format == "custom":
            dataset = dataset.map(format_prompt_custom, batched=True, num_proc=args.num_proc)
        else:
            raise ValueError(f"Unsupported data format: {args.data_format}")
        
        return dataset

    # Data formatting functions for different templates
    def format_prompt_alpaca(samples):
        instructions = samples["instruction"]
        inputs = samples["input"]
        chosens = samples["accepted"]  # DPO uses 'chosen' terminology 
        rejecteds = samples["rejected"]
        
        # Ensure responses are strings
        if isinstance(chosens[0], list):
            chosens = [" ".join(chosen) for chosen in chosens]
        if isinstance(rejecteds[0], list):
            rejecteds = [" ".join(rejected) for rejected in rejecteds]

        prompts = [alpaca_prompt.format(instr, inp, "") for instr, inp in zip(instructions, inputs)]
        
        return {
            "prompt": prompts,
            "chosen": [c + EOS_TOKEN for c in chosens],
            "rejected": [r + EOS_TOKEN for r in rejecteds],
        }
    
    # def format_prompt_chatml(samples):
    #     # Apply chat template using get_chat_template
    #     chat_tokenizer = get_chat_template(
    #         tokenizer,
    #         chat_template="chatml",  # Use ChatML format
    #         mapping={"role": "from", "content": "value", "user": "human", "assistant": "gpt"},
    #         map_eos_token=True,
    #     )
        
        # instructions = samples["instruction"]
        # inputs = samples["input"]
        # chosens = samples["accepted"]
        # rejecteds = samples["rejected"]
        
        # # Ensure responses are strings
        # if isinstance(chosens[0], list):
        #     chosens = [" ".join(chosen) for chosen in chosens]
        # if isinstance(rejecteds[0], list):
        #     rejecteds = [" ".join(rejected) for rejected in rejecteds]
        
        # # Combine instruction and input into a single user message
        # user_messages = [f"{instruction} {input}".strip() for instruction, input in zip(instructions, inputs)]
        
        # # Create prompt template without responses
        # prompts = []
        # for user_msg in user_messages:
        #     chat_data = [{"role": "user", "content": user_msg}]
        #     prompt = chat_tokenizer.apply_chat_template(chat_data, tokenize=False, add_generation_prompt=True)
        #     prompts.append(prompt)
        
        # # Create full sequences for chosen and rejected
        # chosen_full_sequences = []
        # rejected_full_sequences = []
        
        # for user_msg, chosen, rejected in zip(user_messages, chosens, rejecteds):
        #     # Create chat data for chosen and rejected
        #     chosen_chat = [
        #         {"role": "user", "content": user_msg},
        #         {"role": "assistant", "content": chosen}
        #     ]
        #     rejected_chat = [
        #         {"role": "user", "content": user_msg},
        #         {"role": "assistant", "content": rejected}
        #     ]
            
        #     # Apply chat template
        #     chosen_full = chat_tokenizer.apply_chat_template(chosen_chat, tokenize=False)
        #     rejected_full = chat_tokenizer.apply_chat_template(rejected_chat, tokenize=False)
            
        #     chosen_full_sequences.append(chosen_full)
        #     rejected_full_sequences.append(rejected_full)
        
        # return {
        #     "prompt": prompts,
        #     "chosen": chosen_full_sequences,
        #     "rejected": rejected_full_sequences,
        # }
    
    def format_prompt_custom(samples):
        # Customize this function based on your dataset structure
        # Example: Assuming dataset has question, accepted_answer, rejected_answer fields
        questions = samples["question"]
        chosen_answers = samples["accepted_answer"]
        rejected_answers = samples["rejected_answer"]
        
        prompts = [f"Q: {q}\nA: " for q in questions]
        
        return {
            "prompt": prompts,
            "chosen": [f"Q: {q}\nA: {c}{EOS_TOKEN}" for q, c in zip(questions, chosen_answers)],
            "rejected": [f"Q: {q}\nA: {r}{EOS_TOKEN}" for q, r in zip(questions, rejected_answers)],
        }

    # Load and format dataset
    print("Loading and formatting dataset...")
    dataset = load_and_format_dataset()
    print("Dataset ready with", len(dataset), "examples")

    # Configure DPO training
    dpo_config = DPOConfig(
        max_length=args.max_seq_length,
        max_prompt_length=args.max_prompt_length,
        max_target_length=args.max_target_length,
        beta=args.beta,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        optim=args.optim,
        lr_scheduler_type=args.lr_scheduler_type,
        max_steps=args.max_steps,
        num_train_epochs=args.num_train_epochs,
        fp16=not is_bfloat16_supported(),
        bf16=is_bfloat16_supported(),
        output_dir=args.output_dir,
        report_to=args.report_to,
        logging_steps=args.logging_steps,
        warmup_ratio=args.warmup_ratio if args.warmup_ratio else None,
        warmup_steps=args.warmup_steps if args.warmup_steps else None,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )

    # Initialize DPO Trainer (no ref_model needed)
    dpo_trainer = DPOTrainer(
        model=model,
        args=dpo_config,
        train_dataset=dataset,
        tokenizer=tokenizer,
        beta=args.beta,
        max_length=args.max_seq_length,
        max_prompt_length=args.max_prompt_length,
    )

    # Training and saving
    print(f"Starting DPO training for {args.max_steps} steps...")
    dpo_trainer.train()
    print("DPO training completed!")
    
    # Model saving/pushing
    if args.save_model:
        print(f"Saving model to {args.save_path}...")
        if args.save_gguf:
            if isinstance(args.quantization, list):
                for quantization_method in args.quantization:
                    print(f"Saving GGUF model with quantization: {quantization_method}")
                    model.save_pretrained_gguf(
                        args.save_path,
                        tokenizer,
                        quantization_method=quantization_method,
                    )
                    if args.push_model:
                        print(f"Pushing GGUF model to Hub: {args.hub_path} with quantization: {quantization_method}")
                        model.push_to_hub_gguf(
                            hub_path=args.hub_path,
                            hub_token=args.hub_token,
                            quantization_method=quantization_method,
                        )
            else:
                print(f"Saving GGUF model with quantization: {args.quantization}")
                model.save_pretrained_gguf(
                    args.save_path,
                    tokenizer,
                    quantization_method=args.quantization,
                )
                if args.push_model:
                    print(f"Pushing GGUF model to Hub: {args.hub_path}")
                    model.push_to_hub_gguf(
                        hub_path=args.hub_path,
                        hub_token=args.hub_token,
                        quantization_method=args.quantization,
                    )
        else:
            print(f"Saving model with method: {args.save_method}")
            model.save_pretrained_merged(args.save_path, tokenizer, args.save_method)
            if args.push_model:
                print(f"Pushing model to Hub: {args.hub_path}")
                model.push_to_hub_merged(args.save_path, tokenizer, args.hub_token)
    else:
        print("Warning: The model is not saved!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="🚀 DPO Fine-Tuning with Unsloth")
    
    # Model Options
    model_group = parser.add_argument_group("🤖 Model Options")
    model_group.add_argument('--model_name', type=str, default="unsloth/llama-3.2-1b-Instruct",
        help="Base model name (default: unsloth/llama-3.2-1b-Instruct)")
    model_group.add_argument('--max_seq_length', type=int, default=4096,
        help="Maximum sequence length (default: 4096)")
    model_group.add_argument('--max_prompt_length', type=int, default=2048,
        help="Maximum prompt length (default: 2048)")
    model_group.add_argument('--max_target_length', type=int, default=2048,
        help="Maximum target length (default: 2048)")
    model_group.add_argument('--dtype', type=str, default=None,
        help="Data type (auto-detected by default)")
    model_group.add_argument('--load_in_4bit', action='store_true',
        help="Use 4-bit quantization")

    # LoRA Options
    lora_group = parser.add_argument_group("🧠 LoRA Options")
    lora_group.add_argument('--r', type=int, default=64,
        help="LoRA rank (default: 64)")
    lora_group.add_argument('--lora_alpha', type=int, default=64,
        help="LoRA alpha (default: 64)")
    lora_group.add_argument('--lora_dropout', type=float, default=0.0,
        help="LoRA dropout (default: 0.0)")
    lora_group.add_argument('--bias', type=str, default="none",
        help="Bias handling (default: none)")
    lora_group.add_argument('--use_gradient_checkpointing', type=str, default="unsloth",
        help="Gradient checkpointing method (default: unsloth)")
    lora_group.add_argument('--random_state', type=int, default=3407,
        help="Random seed (default: 3407)")
    lora_group.add_argument('--use_rslora', action='store_true',
        help="Use rank stabilized LoRA")
    lora_group.add_argument('--loftq_config', type=str, default=None,
        help="Configuration for LoftQ")

    # Dataset Options
    data_group = parser.add_argument_group("📁 Dataset Options")
    data_group.add_argument('--dataset', type=str, default="HuggingFaceH4/ultrafeedback_binarized",
        help="HuggingFace dataset name or path to local dataset file (.txt, .json, .csv, .xlsx)")
    data_group.add_argument('--csv_path', type=str, default=None,
        help="Path to custom CSV dataset")
    data_group.add_argument('--data_format', type=str, default="alpaca", choices=["alpaca", "chatml", "custom"],
        help="Dataset format: 'alpaca', 'chatml', or 'custom'")
    data_group.add_argument('--num_proc', type=int, default=4,
        help="Number of processes for dataset preprocessing (default: 4)")

    # DPO Training Options
    training_group = parser.add_argument_group("🎓 Training Options")
    training_group.add_argument('--beta', type=float, default=0.1,
        help="DPO loss scaling parameter (default: 0.1)")
    training_group.add_argument('--per_device_train_batch_size', type=int, default=2,
        help="Batch size per device (default: 2)")
    training_group.add_argument('--gradient_accumulation_steps', type=int, default=4,
        help="Gradient accumulation steps (default: 4)")
    training_group.add_argument('--warmup_ratio', type=float, default=0.1,
        help="Warmup ratio (default: 0.1)")
    training_group.add_argument('--warmup_steps', type=int, default=None,
        help="Warmup steps (default: None, uses warmup_ratio instead)")
    training_group.add_argument('--max_steps', type=int, default=1000,
        help="Total training steps (default: 1000)")
    training_group.add_argument('--num_train_epochs', type=int, default=None,
        help="Number of training epochs (default: None, uses max_steps instead)")
    training_group.add_argument('--learning_rate', type=float, default=5e-6,
        help="Learning rate (default: 5e-6)")
    training_group.add_argument('--optim', type=str, default="adamw_8bit",
        help="Optimizer (default: adamw_8bit)")
    training_group.add_argument('--lr_scheduler_type', type=str, default="linear",
        help="LR scheduler (default: linear)")
    training_group.add_argument('--weight_decay', type=float, default=0.0,
        help="Weight decay (default: 0.0)")
    training_group.add_argument('--seed', type=int, default=42,
        help="Random seed (default: 42)")

    # Report/Logging Options
    report_group = parser.add_argument_group("📊 Report Options")
    report_group.add_argument('--report_to', type=str, default="tensorboard",
        choices=["azure_ml", "clearml", "codecarbon", "comet_ml", 
                 "dagshub", "dvclive", "flyte", "mlflow", 
                 "neptune", "tensorboard", "wandb", "all", "none"],
        help="Reporting integrations (default: tensorboard)")
    report_group.add_argument('--logging_steps', type=int, default=10,
        help="Logging steps (default: 10)")
    report_group.add_argument('--output_dir', type=str, default="dpo_outputs",
        help="Output directory (default: dpo_outputs)")

    # Saving Options
    save_group = parser.add_argument_group('💾 Save Options')
    save_group.add_argument('--save_model', action='store_true',
        help="Save trained model")
    save_group.add_argument('--save_method', type=str, default="merged_16bit",
        choices=["merged_16bit", "merged_4bit", "lora"],
        help="Save method (default: merged_16bit)")
    save_group.add_argument('--save_gguf', action='store_true',
        help="Export to GGUF format")
    save_group.add_argument('--save_path', type=str, default="dpo_model",
        help="Model save path (default: dpo_model)")
    save_group.add_argument('--quantization', type=str, default=["q8_0"], nargs="+",
        help="GGUF quantization methods (default: q8_0)")

    # Push Options
    push_group = parser.add_argument_group('🚀 Push Options')
    push_group.add_argument('--push_model', action='store_true',
        help="Push to HuggingFace Hub")
    push_group.add_argument('--hub_path', type=str, default="your-org/dpo-model",
        help="HF Hub repo name (default: your-org/dpo-model)")
    push_group.add_argument('--hub_token', type=str, default=None,
        help="HF Hub token")

    args = parser.parse_args()
    run(args)