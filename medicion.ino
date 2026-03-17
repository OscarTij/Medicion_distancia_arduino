/*
  MLP 1-5-5-1 para Arduino / ESP32
  - Entrada escalar x
  - Estandarización (x - mean) / sd
  - Dense(5, ReLU) -> Dense(5, ReLU) -> Dense(1, Linear)
  Pesos y bias tomados del entrenamiento (Keras).
*/

#include <Arduino.h>

// ======= Escalado de entrada (StandardScaler) =======
const float X_MEAN = 3.8f;
const float X_SD   = 1.24689432f;

// ======= Capa 1: Dense(1 -> 5, ReLU) =======
const float w1[8] = {
  0.16460235f,  1.9305778f,   0.14861396f, -0.183894f,    1.4760165f,   2.7355921f, 0.07147789f,  0.707551f
};
const float bias1[8] = {
  -0.13061057f,  0.07571295f, -0.11963991f,  0.702008f,   -0.561432f,   -1.4329908f, 1.0199717f,   0.8125738f 
};

// ======= Capa 2: Dense(5 -> 5, ReLU) =======
const float w2[8][8] = {
  { -5.6607276e-01f,  1.7126435e-01f, -4.1190878e-01f, -4.9299186e-01f, -2.9055804e-03f,  4.5263997e-01f,  2.8184089e-01f, -1.1149227e-01f  },
  { -1.0608486e+00f,  9.9081808e-01f,  1.1680775e+00f,  1.3091253e+00f, 1.1960487e+00f, -4.7588420e-01f, -1.6049992e+00f,  1.2657145e+00f },
  { 2.4840643e-01f, -4.4576204e-01f,  1.2733198e-02f, -2.2227627e-01f, -4.7882286e-01f,  1.7041168e-01f, -2.4032624e-01f, -7.6578014e-02f },
  { 8.4620154e-01f, -9.9001306e-01f, -9.2721564e-01f, -1.5136443e+00f, -7.5756955e-01f,  1.2451541e+00f,  1.4703205e+00f, -1.4534396e+00f  },
  { -1.1279348e+00f,  1.7414018e+00f,  1.2460032e+00f,  1.7470728e+00f, 1.0472873e+00f, -8.1405997e-01f, -1.0239645e+00f,  1.5213041e+00f },
  { -2.3121235e+00f,  2.4993064e+00f,  2.3335521e+00f,  3.0306358e+00f, 2.0953798e+00f, -2.0346622e+00f, -2.1276908e+00f,  2.2231607e+00f },
  { -7.2266513e-01f,  9.6021003e-01f,  7.9489195e-01f,  1.1585828e+00f, 1.2755538e+00f, -1.2453268e+00f, -8.3080494e-01f,  3.8812199e-01f },
  { -1.1637416e+00f,  1.5616609e+00f,  1.0515543e+00f,  1.5923251e+00f, 9.9223542e-01f, -6.7988777e-01f, -1.4313278e+00f,  1.6390319e+00f },
};
const float bias2[8] = { -0.6249653f,   0.6127354f,   0.57532454f,  0.61640143f,  0.57192546f, -0.494093f, -0.6165177f,   0.5853079f };

// ======= Capa 3: Dense(5 -> 1, Linear) =======
const float w3[8] = { -1.8093607f, 1.7996631f, 1.9559497f, 1.7824693f, 1.878991f, -2.0337007f, -1.6179074f, 1.8410549f };
const float bias3 = 0.45412526f;

// ---------- Utilidades ----------
static inline float relu(float x) { return (x > 0.0f) ? x : 0.0f; }

// x_raw: valor en la escala original (antes de normalizar)
float run_mlp(float x_raw) {
  // 1) Estandarizar entrada
  float x = (x_raw - X_MEAN) / X_SD;

  // 2) Capa 1 (1 -> 5) con ReLU
  float h1[8];
  for (int i = 0; i < 5; ++i) {
    h1[i] = x * w1[i] + bias1[i];
    h1[i] = relu(h1[i]);
  }

  // 3) Capa 2 (5 -> 5) con ReLU
  float h2[8];
  for (int j = 0; j < 5; ++j) {
    float acc = bias2[j];
    for (int i = 0; i < 5; ++i) {
      acc += h1[i] * w2[i][j];
    }
    h2[j] = relu(acc);
  }

  // 4) Capa de salida (5 -> 1) lineal
  float y = bias3;
  for (int i = 0; i < 5; ++i) {
    y += h2[i] * w3[i];
  }
  return y;
}

void setup() {
  Serial.begin(115200);
  delay(300);

  Serial.println(F("MLP 1-5-5-1 — Inferencia"));

  // Pruebas rápidas
  float tests[] = {1.0f, 1.5f, 2.0f, 2.5f};
  int n = sizeof(tests) / sizeof(tests[0]);
  for (int i = 0; i < n; ++i) {
    float v  = tests[i];
    float yp = run_mlp(v);
    Serial.print(F("x=")); Serial.print(v, 6);
    Serial.print(F(" -> y=")); Serial.println(yp, 6);
  }

  // Ejemplo individual
  //float x_example = 2.0f;
  //float y_pred = run_mlp(x_example);
  //Serial.print(F("Ejemplo x=")); Serial.print(x_example, 6);
  //Serial.print(F(" -> y="));   Serial.println(y_pred, 6);
}

void loop() {
  // Leer un número por Serial y predecir
  float Codi = 0;
  float Vin = 0;
  Codi = analogRead(A0);
  Vin = Codi * 0.00488758553274;
  Serial.println(run_mlp(Vin));
  delay(2000);

  //if (Serial.available()) {
  //  String s = Serial.readStringUntil('\n');
  //  s.trim();
  //  if (s.length() > 0) {
  //    float x_in = s.toFloat();
  //    float y_out = run_mlp(x_in);
  //    Serial.print(F("x=")); Serial.print(x_in, 6);
  //    Serial.print(F(" -> y=")); Serial.println(y_out, 6);
  //  }
  //}
}
