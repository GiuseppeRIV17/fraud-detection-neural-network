# Sistema de Detección de Fraude Bancario en Tiempo Real (Deep MLP + FastAPI)

Arquitectura *end-to-end* de aprendizaje profundo y despliegue como microservicio REST para la detección de fraude en transacciones con tarjeta de crédito bajo escenarios de desbalance extremo de clases.

---

## Arquitectura del Sistema

1. **Pipeline de Entrenamiento (`fraud_detection_neural_network.ipynb`):**
   - **Dataset:** 284,807 transacciones bancarias reales anonimizadas mediante Análisis de Componentes Principales (`V1`–`V28`), más `Time` y `Amount` (tasa base de fraude: **0.172%**).
   - **Preprocesamiento sin Fuga de Datos (*Data Leakage*):** Partición estratificada (`70%` entrenamiento, `15%` validación, `15%` prueba) aplicando `RobustScaler` exclusivamente sobre `Time` y `Amount` ajustado únicamente en el conjunto de entrenamiento.
   - **Red Neuronal Profunda (MLP):** Arquitectura secuencial en TensorFlow/Keras (`128 -> 64 -> 32 -> 1`) con activaciones `ReLU`, capas `BatchNormalization`, regularización `Dropout (0.3 / 0.2)` y salida sigmoidea.
   - **Manejo de Desbalance y Calibración:** Entrenamiento ponderado por inversa de frecuencia de clase (~289x para la clase minoritaria) y optimización de umbral de decisión sobre curva Precision-Recall (`PR-AUC: 0.7713`, `ROC-AUC: 0.9827` en conjunto de prueba).

2. **Microservicio de Inferencia (`app.py`):**
   - **Framework & Servidor:** FastAPI + Uvicorn (ASGI) exponiendo una interfaz *stateless* HTTP/JSON.
   - **Validación de Contratos:** Esquemas estrictos con Pydantic (`TransaccionRequest`) que rechazan peticiones malformadas (`HTTP 422`) antes de ejecutar inferencia.
   - **Motor de Decisión por Niveles:**
     - `APPROVE` ($P < 0.85$): Transacción legítima aprobada sin fricción.
     - `REVIEW` ($0.85 \le P < 0.9985$): Riesgo medio; dispara autenticación multifactor (OTP / 2FA).
     - `BLOCK` ($P \ge 0.9985$): Riesgo alto; bloqueo preventivo inmediato.

---

## Estructura del Repositorio

```text
fraud-detection-neural-network/
├── app.py                                # Microservicio REST (FastAPI)
├── fraud_detection_neural_network.ipynb  # Análisis exploratorio, entrenamiento y evaluación
├── fraud_detection_mlp.keras             # Pesos y arquitectura de la red neuronal entrenada
├── robust_scaler.joblib                  # Escalador matemático serializado
├── model_config.json                     # Metadatos y umbrales calibrados de producción
├── requirements.txt                      # Dependencias del entorno Python
└── README.md                             # Documentación técnica