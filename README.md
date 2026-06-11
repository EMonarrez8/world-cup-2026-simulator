# Simulador Estadístico de la Copa del Mundo 2026

Este proyecto es un simulador probabilístico interactivo desarrollado en Python y desplegado con Streamlit para proyectar los escenarios de la Copa del Mundo 2026 mediante simulaciones de Monte Carlo (10,000 iteraciones del torneo).

## Características Técnicas

* **Modelado de Resultados:** Clasificador XGBoost optimizado mediante pesos de muestra basados en la importancia del torneo y decaimiento del tiempo (*time decay*).
* **Calibración de Probabilidades:** Integración de `CalibratedClassifierCV` con regresión isotónica para corregir la sobreconfianza táctica de los árboles de decisión y optimizar el LogLoss ponderado (~1.11).
* **Consistencia Clasificador-Regresor:** Uso de regresores de Poisson para estimar los goles esperados (xG) de cada selección.
* **Ajuste de Dixon-Coles:** Implementación de un factor de dependencia ($\tau$) para corregir el subajuste de empates en marcadores bajos (0-0, 1-1), alineando el modelo con la distribución histórica real de torneos FIFA.
* **Mitigación de Fuga de Datos (*Data Leakage*):** Estricto desfase temporal (`shift`) en el cálculo de variables de rendimiento y forma reciente de los equipos.

## Estructura del Repositorio

* `app.py`: Código principal de la aplicación de Streamlit y el pipeline de entrenamiento/simulación.
* `results.csv`: Historial completo de partidos internacionales para el entrenamiento del modelo.
* `fifa_ranking.csv`: Datos históricos de puntos y posiciones del Ranking FIFA.
* `world_cup_groups.csv`: Configuración oficial de los grupos para el torneo de 48 selecciones.
* `requirements.txt`: Dependencias del entorno de ejecución.

## Cómo Ejecutar el Proyecto Localmente

1. Clonar el repositorio o descargar los archivos.
2. Instalar las dependencias necesarias:
   ```bash
   pip install -r requirements.txt
   ```
3. Ejecutar la aplicación de Streamlit:
   ```bash
   streamlit run app.py
   ```
