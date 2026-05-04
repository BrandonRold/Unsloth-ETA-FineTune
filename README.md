# 🦙 Unsloth ETA Intent Classifier  
### Fine‑tuning de Llama‑3.2‑3B‑Instruct para clasificación de consultas humanas sin vector store

## 📌 Descripción general
Este repositorio contiene un proyecto de **fine‑tuning supervisado** utilizando **Unsloth** y el modelo **Llama‑3.2‑3B‑Instruct**, con el objetivo de entrenar una IA capaz de **clasificar consultas humanas en lenguaje natural** y devolver **únicamente etiquetas predefinidas**, sin generar texto adicional.

El modelo está optimizado para funcionar como un **clasificador semántico** que interpreta preguntas reales de usuarios y responde con una etiqueta específica, por ejemplo:

```
@DISTANCIA_USUARIO@
```

A diferencia de otros sistemas, este proyecto **no utiliza bases vectoriales, embeddings ni RAG**.  
Toda la inteligencia proviene del entrenamiento directo del modelo mediante un dataset curado de *context responses*.

---

## 🎯 Propósito del proyecto
El objetivo es permitir que una persona escriba cualquier consulta relacionada con distancia, ubicación o tiempo estimado, incluso con errores o variaciones lingüísticas, y que la IA:

1. **Comprenda la intención real del usuario**  
2. **Clasifique la consulta**  
3. **Devuelva únicamente la etiqueta correspondiente**, sin explicaciones ni texto adicional  

Ejemplos de entradas reales:

- “A qué distancia está la procesión de mi casa”  
- “Estoy lejos del punto de encuentro?”  
- “Cuánto falta para llegar?”  

Salida esperada:

```
@DISTANCIA_USUARIO@
```

Este comportamiento está garantizado gracias al fine‑tuning con ejemplos cuidadosamente diseñados.

---

## 🧠 Enfoque del entrenamiento
El entrenamiento se basa en un archivo de contexto que contiene:

- Variaciones reales de escritura humana  
- Errores ortográficos y gramaticales  
- Sinónimos y expresiones coloquiales  
- Intenciones posibles  
- La respuesta exacta que debe devolver el modelo  

Ejemplo de par entrenamiento:

**Prompt del usuario:**  
```
A qué distancia está la procesión de mi casa
```

**Respuesta esperada:**  
```
@DISTANCIA_USUARIO@
```

Este enfoque permite que el modelo funcione como un **clasificador determinista**, sin necesidad de vector stores ni pipelines complejos.

---

## 🏗️ Estructura del repositorio

```
Unsloth-ETA-FineTune/
│
├── train.py          # Entrenamiento del modelo con Unsloth + LoRA
├── test.py           # Pruebas de clasificación del modelo fine-tuneado
├── train.csv  # Dataset de entrenamiento (context responses)
│
└── README.md
```

---

## 🚀 Entrenamiento del modelo (`train.py`)
El script `train.py` realiza:

- Carga del modelo base **Llama‑3.2‑3B‑Instruct**
- Aplicación de **LoRA/QLoRA** para entrenamiento eficiente
- Lectura del dataset de intents
- Ajuste del modelo para responder únicamente con etiquetas
- Exportación del modelo final listo para inferencia en Python

Este proceso es rápido, económico y optimizado gracias a Unsloth.

---

## 🧪 Pruebas de inferencia (`test.py`)
El archivo `test.py` permite:

- Cargar el modelo fine‑tuneado  
- Enviar consultas reales  
- Verificar que la IA clasifique correctamente  
- Confirmar que la salida sea **exacta**, sin texto adicional  

Ejemplo:

```
Input:  "Estoy lejos del punto de encuentro?"
Output: "@DISTANCIA_USUARIO@"
```

---

## 🔌 Integración futura con API en Python
Aunque la API aún no está implementada, el proyecto está diseñado para integrarse fácilmente con:

- **FastAPI**
- **Flask**
- **Django REST Framework**

La API recibirá texto del usuario → lo enviará al modelo → devolverá la etiqueta correspondiente.

---

## 🧩 Tecnologías utilizadas
- **Unsloth**  
- **Llama‑3.2‑3B‑Instruct**  
- **LoRA / QLoRA**  
- **Python 3.10+**  
- **Transformers**  
- **CUDA (opcional)**  

---

## 📈 Objetivo final
Construir un modelo:

- Preciso  
- Determinista  
- Fácil de integrar  
- Sin dependencias externas (vector stores, embeddings, bases de datos)  
- Ideal para sistemas de clasificación semántica en tiempo real  

---

## 📬 Próximos pasos
- Implementar la API REST  
- Ampliar el dataset con más intents  
- Crear un evaluador automático de accuracy  
- Publicar el modelo en HuggingFace  
