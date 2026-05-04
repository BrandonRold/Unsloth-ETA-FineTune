# 1. SIEMPRE primero Unsloth para activar las optimizaciones de memoria
from unsloth import FastLanguageModel, is_bfloat16_supported
from unsloth.chat_templates import train_on_responses_only

# 2. Luego el resto de librerías
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig # <--- Asegúrate de que SFTConfig esté aquí
import torch

# --- Configuración del Modelo ---
src_model = "unsloth/Llama-3.2-3B-Instruct"
new_model = "Llama-3.2-3B-trained"

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = src_model,
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)

# --- Preparación del Dataset ---
dataset = load_dataset('csv', data_files='./train.csv')

def format_chat_template(row):
    row_json = [
        {"role": "user", "content": row["Context"]},
        {"role": "assistant", "content": row["Response"]}
    ]
    row["text"] = tokenizer.apply_chat_template(row_json, tokenize=False)
    return row

dataset = dataset["train"].map(format_chat_template, num_proc=4)
dataset = dataset.train_test_split(test_size=0.1)

# --- Configuración de LoRA ---
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none", 
    use_gradient_checkpointing = "unsloth", 
    random_state = 3407,
)

# --- Configuración del Trainer (Versión 2026) ---
trainer = SFTTrainer(
    model = model,
    train_dataset = dataset["train"],
    eval_dataset = dataset["test"],
    processing_class = tokenizer, # Reemplaza a 'tokenizer'
    args = SFTConfig(
        dataset_text_field = "text", # Ahora va dentro de SFTConfig
        max_seq_length = 2048,
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 60,
        learning_rate = 2e-4,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "model_traning_outputs",
        report_to = "none",
        eval_strategy = "steps",
        eval_steps = 0.2,
    ),
)

# Parche para entrenar solo en las respuestas del asistente
trainer = train_on_responses_only(
    trainer,
    instruction_part = "<|start_header_id|>user<|end_header_id|>\n\n",
    response_part = "<|start_header_id|>assistant<|end_header_id|>\n\n",
)

# --- Iniciar Entrenamiento ---
trainer.train()

# Guardar
model.save_pretrained(new_model)
tokenizer.save_pretrained(new_model)
