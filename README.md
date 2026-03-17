# Medición de Distancia usando una Red Neuronal en Arduino

Este proyecto implementa una **red neuronal entrenada en Python usando TensorFlow** para estimar la distancia a partir del voltaje de salida de un sensor óptico. Los parámetros del modelo entrenado se exportan y se implementan en un microcontrolador Arduino para realizar inferencias directamente en hardware embebido.

## Descripción General del Proyecto

El sistema utiliza una configuración óptica simple compuesta por:

- Un tubo de PVC  
- Un sensor de luz colocado en un extremo  
- Una fuente LED móvil dentro del tubo  

A medida que el LED se acerca o se aleja del sensor, el voltaje medido por el sensor cambia. Se entrena una red neuronal para aprender la relación entre **el voltaje del sensor y la distancia**.

Los parámetros del modelo entrenado (pesos y sesgos) se transfieren posteriormente a una implementación en Arduino que realiza la estimación de distancia en tiempo real.

## Arquitectura del Sistema

1. El sensor mide la intensidad de luz (voltaje).
2. El voltaje se utiliza como entrada para la red neuronal.
3. La red neuronal predice la distancia correspondiente.
4. El modelo se ejecuta en Arduino utilizando los parámetros entrenados.

## Modelo de Aprendizaje Automático

La red neuronal fue implementada utilizando TensorFlow/Keras.

Características principales:

- Entrada: voltaje del sensor normalizado  
- Capa oculta con activación ReLU  
- Capa de salida lineal  
- Función de pérdida: Error Cuadrático Medio (MSE)

El modelo se entrena utilizando datos experimentales recopilados del sistema físico.

## Proceso de Entrenamiento

El script en Python realiza:

- Normalización de datos usando `StandardScaler`
- Entrenamiento de la red neuronal
- Visualización de la pérdida durante el entrenamiento
- Evaluación de las predicciones del modelo
- Extracción de los pesos y sesgos entrenados para su implementación en Arduino

Bibliotecas utilizadas:

- TensorFlow / Keras  
- NumPy  
- Scikit-learn  
- Matplotlib  

## Implementación Embebida

Los parámetros de la red neuronal entrenada se extraen del modelo de TensorFlow y se implementan manualmente en código de Arduino.

El programa en Arduino:

- Lee el voltaje analógico del sensor de luz  
- Aplica la misma normalización utilizada durante el entrenamiento  
- Ejecuta el *forward pass* de la red neuronal  
- Estima la distancia a partir de la lectura del sensor  

Este enfoque permite ejecutar un modelo de aprendizaje automático entrenado en un **sistema embebido con recursos limitados**.

## Archivos

- `red_neuronal.py`  
  Script en Python utilizado para entrenar la red neuronal y extraer los parámetros del modelo.

- `medicion.ino`  
  Implementación en Arduino de la inferencia de la red neuronal utilizando los parámetros entrenados.

## Tecnologías Utilizadas

- Python  
- TensorFlow / Keras  
- NumPy  
- Scikit-learn  
- Arduino  
- C/C++ embebido  

## Aplicaciones

Este tipo de enfoque puede utilizarse en:

- Calibración de sensores  
- Modelado no lineal de sensores  
- Sistemas de aprendizaje automático embebidos  
- Sistemas de medición de bajo costo  

## Autor

Proyecto de estudiante de ingeniería enfocado en la integración de **sistemas embebidos y aprendizaje automático**.
