import numpy as np
import tensorflow as tf
#definicnedo el modelo de la red neuronal
from tensorflow.keras.models import Sequential
#Definiendo las capas
from tensorflow.keras.layers import Dense
from joblib import dump, load


import matplotlib.pyplot as plt

#entrada
P= np.array([[0.38], [2.63],[3.35], [3.86],[4.13],[4.34],[4.47],[4.55],[4.63],[4.72],[4.74]])
#Salida
T= np.array([[0], [10]  ,[20],   [30],  [40],  [50],  [60],  [70],  [80],  [90.0],[100]])

from sklearn.preprocessing import StandardScaler #pip install -U scikit-learn
scaler=StandardScaler().fit(P)
print("Media:", scaler.mean_)
print("Desviación estándar:", scaler.scale_)

P=scaler.transform(P)


#hiperparametros del algoritmo (taza de aprendizaje, numero de epocas, capass ocultas, etc.)
epochs=8000
lr=0.0025
hiddenNodes=8 #2


#inicializar pesos y sesgos
#aleatorios distribuidos normalmente (media 0, varianza pequeña).
weight_initializer=tf.keras.initializers.RandomNormal()
#indica que los biases (sesgos) se inicializan en cero
bias_initializer=tf.keras.initializers.Zeros()

#Definir la arquitectura de la red neuronal
model=Sequential()  #existen otras capas retroalimentadas
model.add(Dense(hiddenNodes, activation='relu',input_dim=1))
model.add(Dense(8, activation='linear'))
#model.add(Dense(8, activation='tanh'))
#model.add(Dense(8, activation='linear'))
model.add(Dense(1,activation='linear')) #Default is linear
model.summary()

#Declarando la funcion de perdida que mas se adecua al modelo
loss='mse'
#SGD = Stochastic Gradient Descent
optimizer=tf.keras.optimizers.SGD(learning_rate=lr)  
#compilacion del modelo seleccionado
model.compile(loss=loss,
              optimizer='adam',
              metrics=['mse'])  

#Entrenamiento del modelo
history=model.fit(P, T,epochs=epochs, verbose=1) #verbose=1 show results (slow)
plt.xlabel('Epocas')
plt.ylabel('Perdida')
#verificar overfitting entre resultados de entrenamiento u prueba
plt.plot(history.epoch, np.array(history.history['loss']), 'b', label='Train Loss')
plt.legend()
plt.grid()


#Evaluacopn del modelo
plt.figure()
predict=model.predict(P)
plt.xlabel('votaje (V)')
plt.ylabel('Distancia (cm)')
plt.plot(predict,'r',label='Salida estimada')
plt.plot(T,'b',label='Salida verdadera')

plt.show()




#OBTENIENDO LOS PARAMETROS PARA SER IMPLEMENTADOS EN EL ARDUINO
#PESOS Y BIAS
for layer in model.layers:
    weights = layer.get_weights()  # List of numpy arrays
    print(f'pesos ={weights[0]} y bias {weights[1]}')  # Pesos y bias utilizados en el arduino

model.summary()
print("Media:", scaler.mean_)
print("Desviación estándar:", scaler.scale_)
print('Stop Here!!')












 

