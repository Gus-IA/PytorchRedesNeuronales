# 🧠 MNIST Classifier con PyTorch

Este proyecto es una implementación educativa de un clasificador de dígitos manuscritos utilizando la base de datos MNIST y redes neuronales en PyTorch. A lo largo del código se experimenta con distintas formas de definir y entrenar modelos: desde redes secuenciales básicas hasta arquitecturas con capas residuales personalizadas.

---

## 🔍 Objetivos Aprendidos

### 🔸 1. Carga y preprocesamiento de datos
- Se utiliza `fetch_openml` para obtener el dataset MNIST (784 features por imagen).
- Se normalizan los datos a valores entre 0 y 1.
- Se separan los conjuntos de entrenamiento (60,000) y prueba (10,000).

### 🔸 2. Red neuronal secuencial
- Se define una red secuencial con una capa oculta de 100 neuronas y activación ReLU.
- Se prueba entrenamiento manual con `loss.backward()` y `param -= lr * grad`.
- Luego se utiliza el optimizador `SGD` de PyTorch con `CrossEntropyLoss`.

### 🔸 3. Modelo personalizado
- Se define una clase `Model` que hereda de `torch.nn.Module`.
- Se encapsula la arquitectura y el `forward` en un objeto reusable.
- Se observa que el código es más limpio y extensible.

### 🔸 4. Red con capa residual
- Se implementa una arquitectura con una conexión residual (`x + x1`), lo cual ayuda a que la red aprenda mejor en profundidad.
- Inspirado en las redes ResNet.

---

## 📊 Métrica

- Se evalúa el modelo usando `accuracy_score` de `sklearn`.

---

## 🚀 Requisitos

Instala las dependencias necesarias con:

```bash
pip install -r requirements.txt

🧑‍💻 Autor

Desarrollado por Gus como parte de su aprendizaje en Python e IA.
