from unsloth import FastLanguageModel
import torch
import time

model_id = "./Llama-3.2-3B-trained"

# 1. Cargar el modelo con Unsloth (Mucho más rápido y ligero)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_id,
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)
FastLanguageModel.for_inference(model) # Activa optimizaciones de lectura

instruction = """Eres un clasificador de mensajes para un sistema de seguimiento de procesiones en tiempo real. 
Tu objetivo es leer el mensaje del usuario y responder ÚNICAMENTE con una de las siguientes etiquetas:

- @UBICACION_PROCESION@: Si el usuario pregunta dónde está la procesión, por dónde va o cuál es su posición actual.
- @DISTANCIA_USUARIO@: Si el usuario pregunta a qué distancia está de él o de una ubicación específica.
- @TIEMPO_LLEGADA@: Si el usuario pregunta cuánto tiempo falta para que llegue a su posición.
- @SINCONTEXTO@:Usa esta para saludos, preguntas personales o consejos   o preguntas que no tengan que ver con la procesión.

No des explicaciones, solo la etiqueta."""

def requestToLLM(i, instruction, req):
    t_start = time.time()
    
    # Aplicar el chat template correcto
    messages = [
        {"role": "system", "content": instruction},
        {"role": "user", "content": req},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize = True,
        add_generation_prompt = True, # Crucial para que el modelo sepa que le toca hablar
        return_tensors = "pt",
    ).to("cuda")

    # Generar respuesta
    outputs = model.generate(
        input_ids = inputs,
        max_new_tokens = 64, # Bajamos esto ya que tus respuestas son cortas (códigos)
        use_cache = True,
        temperature = 0.1,    # Más bajo para mayor fidelidad a las reglas
    )
    
    # Decodificar solo la respuesta nueva
    decoded = tokenizer.batch_decode(outputs[:, inputs.shape[1]:], skip_special_tokens=True)[0]
    
    t_end = time.time() - t_start
    print(f"\nPREGUNTA {i} ({t_end:.2f}s.)")
    print(f"User: {req}")
    print(f"LLM: {decoded.strip()}")
    print("===================")

# Pruebas
questions = [
    "Donde esto",
    "Como puedo mejorar?",
    "Necesito una tienda online",
    "Donde esta la procesion",
    "demora en llegar la procesión donde estoy",
    "A que distancia esta de mi",
    "Hola como te llamas"
]

for i, q in enumerate(questions, 1):
    requestToLLM(i, instruction, q)
