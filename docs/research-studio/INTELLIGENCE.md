# NeuroTrace v0.8 · Research Intelligence

- **Tesis visual.** Graphite sigue siendo un instrumento monocromático. Una gráfica domina cada módulo científico. Los acentos se reservan para distinguir medidas y referencias.
- **Jerarquía.** La comparación de modelos combina curvas, umbral y matriz. Analytics reúne el plano de intercambio y una tabla con la referencia sin compresión. Reports y Privacy usan registros planos con procedencia y acciones explícitas.
- **Interacción.** Los controles actualizan la figura sin animar sus coordenadas. El foco, las unidades y el grupo activo conservan sus etiquetas. La navegación superior permanece visible.

Experimento fijado antes de medir: ajuste con 12 grupos (semilla 8041), diseño con 6 grupos (semilla 8043), desarrollo sintético con 8 grupos (semilla 8042). Las tres realizaciones usan streams de generación independientes y grupos con namespace. Las ventanas de 4 s son disjuntas. El umbral de decisión 0.5 y los hiperparámetros se fijan de antemano. El frente de selección usa únicamente el grupo de diseño. Desarrollo informa desempeño sin seleccionar códecs, umbrales ni modelos. La auditoría del autoencoder usa el grupo de diseño y reproduce la normalización del artefacto con el conjunto sintético que lo entrenó. El corpus privado y su partición reservada quedan fuera de Studio.

## Protocolo y procedencia

Las ventanas de 512 muestras por canal usan sim-0 y sim-1 del generador, a 128 Hz. El motor etiqueta como positiva una ventana con al menos un segundo de solapamiento con una anotación sintética. Las cinco familias clásicas usan `eeg_window_features` y el estimador del motor con la opción fija 0. El CNN compacto usa ocho épocas, lote 32, tasa de aprendizaje 0.001 y normalización ajustada en fit. Los seis clasificadores usan el mismo grupo de desarrollo. El umbral se aplica a scores sin calibrar y el SVM transforma su margen mediante una sigmoide. La detección de eventos utiliza el comparador de intervalos existente. El informe incluye precisión, recall, F1, AP, ROC AUC, matrices, curvas y desempeño por evento agregado.

Analytics usa el mismo CNN entrenado sobre fit para puntuar los originales y las reconstrucciones de exactamente las mismas ventanas. Hay 12 puntos de códec: Zlib, cinco objetivos Uniform, cinco Haar y el autoencoder 8×. Cada ventana produce su propio bitstream, incluyendo su cabecera. El frente usa tasa y RMSE del grupo de diseño, con o sin decodificador contabilizado. El modo de desarrollo muestra observaciones independientes. El coste proyectado suma los 19 642 bytes del decodificador a la tasa media observada. El punto de equilibrio estimado frente a float32 es seis ventanas para el autoencoder de este ejemplo.

| Grupo | Semilla | Grupos | Ventanas | Positivas |
| --- | --- | --- | --- | --- |
| Ajuste | 8041 | 12 | 360 | 75 |
| Diseño | 8043 | 6 | 180 | 38 |
| Desarrollo sintético | 8042 | 8 | 240 | 50 |

Los IDs internos se califican por grupo antes de ajustar. Cada semilla inicia una realización independiente del generador. El artefacto del autoencoder se entrenó previamente con semilla 43. El informe no publica ventanas, scores por registro ni identificadores individuales. Este generador es deliberadamente simple y produce separación muy alta para varios clasificadores. No se estima generalización clínica, calibración, significancia o incertidumbre poblacional. La exportación de esta versión ofrece únicamente el informe agregado aprobado.

## Diagnóstico del autoencoder

| Condición de diseño | RMSE de reconstrucción | RMSE al devolver ceros | PRD | RMS de la reconstrucción |
| --- | --- | --- | --- | --- |
| Cruda | 21.89 µV | 21.84 µV | 100.20% | 2.76 µV |
| Pasa banda 0.5–45 Hz | 20.29 µV | 20.22 µV | 100.34% | 2.78 µV |

Las escalas del artefacto (23.71 y 19.88 µV) coinciden con el RMS recalculado de sus 90 ventanas sintéticas crudas. La prueba de decodificación produjo muestras idénticas con el artefacto completo y el decodificador aislado. La saturación de latentes fue 0% en ambas condiciones. El filtro se aplicó al registro completo antes de cortar y con los mismos parámetros de EEG Explorer. La menor RMSE absoluta filtrada coincide con menor energía de entrada y mayor PRD. El artefacto de demostración de dos épocas produce salidas de baja amplitud y pierde desempeño de detección. En desarrollo sintético, el AP del CNN pasó de 1.000 en el original a 0.115 en la reconstrucción. Las observaciones no aíslan la causa del mal aprendizaje; un experimento futuro puede separar duración de entrenamiento, arquitectura y objetivo usando solo grupos nuevos de ajuste y diseño.

## API, reproducción y verificación

- `GET /api/v1/research/report` sirve el informe verificado y su SHA-256. `GET /api/v1/research/export` descarga los mismos bytes mediante un nombre fijo. Ambos rechazan un informe alterado o de procedencia distinta a la permitida.
- `GET /api/v1/research/status` informa las versiones instaladas del proceso FastAPI y verifica la disponibilidad del artefacto y del informe. Las capacidades informadas proceden de las verificaciones locales.
- El motor sigue en v0.6.0. El paquete de Studio y su API son v0.8.0.

Regeneración desde la raíz con el [entorno de Fedora y PyTorch CPU](../../README.md#install-on-fedora):

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv-studio/bin/python -m studio.api.generate_intelligence
sha256sum studio/api/fixtures/research-v08.json
```

La regeneración local reprodujo exactamente las mediciones científicas y el resto de la estructura al excluir los campos de tiempo de máquina. Esos campos y la huella del JSON completo varían al repetir la ejecución.

| Control ECC | Resultado |
| --- | --- |
| Compilación, tipos y lint | Build de producción y TypeScript estricto, Ruff y mypy aprobados. Vite conserva el aviso del módulo Plotly diferido. |
| API | 10 de 10 pruebas. Cobertura del 97% en los cuatro módulos de servicio medidos. Se verificaron casos no autorizados, integridad de exportación, métricas y dominancia. |
| Vitest y navegador | 4 de 4 unitarias y 13 de 13 en Chromium contra FastAPI y Vite locales. Verificación del archivo descargado mediante SHA-256. |
| Accesibilidad y visual | axe sin infracciones WCAG A/AA en las vistas comprobadas de los siete módulos. Revisión visual de escritorio y móvil. Se mantiene pendiente una evaluación manual con lector de pantalla. |
| Recuperación y privacidad | SHA-256 del archivo v0.7.1 y de los 142 archivos restaurados. Las pruebas de navegador observaron solo el mismo origen. Las búsquedas de credenciales se limitaron a los archivos de Studio en alcance. |

### Capturas en Chromium

| Módulo | Escritorio | Móvil |
| --- | --- | --- |
| Model Intelligence | [Captura](screenshots-v0.8/models-desktop.png) | [Captura](screenshots-v0.8/models-mobile.png) |
| Experiment Analytics | [Captura](screenshots-v0.8/analytics-desktop.png) | [Captura](screenshots-v0.8/analytics-mobile.png) |
| Research Reports | [Captura](screenshots-v0.8/reports-desktop.png) | [Captura](screenshots-v0.8/reports-mobile.png) |
| Settings & Privacy | [Captura](screenshots-v0.8/privacy-desktop.png) | [Captura](screenshots-v0.8/privacy-mobile.png) |

[Tasa y detección](screenshots-v0.8/analytics-detection.png) · [Amortización](screenshots-v0.8/analytics-amortization.png)

El punto de recuperación v0.7.1 y sus huellas se conservan únicamente en el workspace local de origen.

```bash
sha256sum -c docs/research-studio/v0.7.1-archive.sha256
recovery=$(mktemp -d)
tar -xzf docs/research-studio/neurotrace-v0.7.1-source.tar.gz -C "$recovery"
(cd "$recovery" && sha256sum --quiet -c "$OLDPWD/docs/research-studio/v0.7.1-source.sha256")
```

La revisión de composición separó la cabecera del visor (semilla 42) de las cabeceras de investigación. Las tres semillas de investigación se muestran en el informe y el grupo visible se identifica junto a cada gráfica.

En la tabla de tasa y distorsión, las RMSE positivas inferiores a 0.01 µV usan notación científica. Esto distingue la cuantización casi exacta de Uniform 2× de la reconstrucción exacta de Zlib.
