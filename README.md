<p align="center">
  <img src="logo.svg" alt="Mining Dispatch" width="140">
</p>

# Mining Dispatch — Detección de Maquinaria Minera (Escritorio)

Aplicación de escritorio para analizar video o cámara en tiempo real y detectar
maquinaria minera (camiones, excavadoras y palas) usando YOLO + tracker. Los
eventos de aparición/desaparición y los ciclos se guardan en una base de datos
local SQLite.

La interfaz de escritorio está hecha con **PySide6 (Qt6)** y no expone API ni
endpoints: todo corre en el equipo del usuario.

---

## Descargar e instalar (Windows)

En la página de **Releases** del repositorio hay dos opciones:

1. **Instalador** (`MiningDispatch-Setup.exe`) — recomendado.
   - Se instala por usuario en `%LOCALAPPDATA%\MiningDispatch` (no requiere
     permisos de administrador).
   - Crea accesos directos en el menú Inicio y, opcionalmente, en el escritorio.
   - Incluye un desinstalador. Tus datos en `data\` se conservan.
2. **ZIP portable** (`MiningDispatch-Windows.zip`).
   - Descomprime donde quieras y ejecuta `MiningDispatch.exe`.
   - La carpeta debe poder escribirse (la base de datos y los videos se guardan
     en `data\`).

La primera vez, Windows SmartScreen puede advertir que el ejecutable no está
firmado. Pulsa **Más información → Ejecutar de todas formas**. La aplicación no
necesita Python instalado: lleva todas sus dependencias.

---

## Compilar el ejecutable (mantenedor)

Requisitos: Windows 10/11, Python 3.11+ y los modelos en `models/`.

```powershell
# Instala dependencias de compilacion en el .venv
.venv\Scripts\python.exe -m pip install -r requirements-build.txt

# Compila el .exe, el ZIP portable y (si esta instalado) el instalador
.\build_windows.ps1 -Clean -Version 1.0.0
```

Resultados en `dist/`:

- `MiningDispatch\` — aplicación completa lista para ejecutar.
- `MiningDispatch-Windows.zip` — versión portable.
- `MiningDispatch-Setup.exe` — instalador (requiere
  [Inno Setup 6](https://jrsoftware.org/isinfo.php)).

Para publicarlo en GitHub, crea un tag `v1.0.0` y súbelo: el workflow
`.github/workflows/build-windows.yml` compila y adjunta los artefactos al
Release. Como los modelos no están versionados en Git, el workflow los descarga
del Release indicado en la variable del repositorio `MODELS_RELEASE_TAG` (debe
contener `best_2.pt` y `best_2.onnx`). También puedes compilar localmente y
subir el instalador/ZIP manualmente al Release.

---

## Requisitos (ejecutar desde el código)

- Python 3.11+
- pip

## Instalación

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate

pip install -r requirements.txt
```

## Configuración

La aplicación abre sin `.env` gracias a los valores por defecto. Si necesitas
cambiar el modelo, la base de datos o el rendimiento:

```bash
cp .env.example .env
```

| Variable | Descripción | Default |
|---|---|---|
| `MODEL_PATH` | Ruta al modelo YOLO (`.pt`) | `models/best.pt` |
| `DB_URL` | URL de la base de datos local | `sqlite:///data/eventos.db` |
| `VIDEO_PATH` | Video sugerido al abrir | vacío |
| `CAMERA_SOURCE` | Índice de webcam o URL RTSP | `0` |
| `CONFIDENCE_THRESHOLD` | Umbral de confianza | `0.5` |
| `TRACK_SKIP` | Procesar 1 de cada N frames | `5` |
| `TRACK_IMGSZ` | Resolución de inferencia | `256` |
| `FRAMES_AUSENCIA` | Frames sin ver un track | `90` |
| `FORZAR_CPU` | Ignorar GPU y usar CPU | `true` |
| `OCR_HABILITADO` | Leer números de flota | `false` |
| `CLASIFICADOR_HABILITADO` | Clasificar estado operativo | `false` |

---

## Uso

```bash
python app.py
```

La aplicación se organiza en módulos accesibles desde la barra lateral:

1. **Dashboard** — KPIs, gráficos de detecciones/criticidad y actividad reciente.
2. **Mapa topológico** — editor de zonas de grabación y conexiones sobre un
   plano de mina; cada zona agrupa sus videos.
3. **Analizar videos** — analiza videos sueltos o todos los videos de un mapa
   (cola con progreso, cancelar/eliminar, detalle por doble clic).
4. **Historial** — biblioteca de videos analizados en vista de cuadrícula o lista.
5. **Reportes** — genera y abre PDF por video, zona o periodo.
6. **Eventos** — eventos inteligentes por criticidad; doble clic abre el video
   en el instante exacto.
7. **Configuración** — parámetros del pipeline persistidos en `.env`.

Los eventos se almacenan en `data/eventos.db` (SQLite).

### Exportar el video anotado (modo rápido, sin tiempo real)

Para equipos sin GPU el análisis en vivo puede ir a pocos FPS. Activa
**▸ Exportar video anotado** antes de pulsar **Iniciar**: el sistema procesa el
video lo más rápido posible y escribe todos los fotogramas originales con sus
bounding boxes en un archivo. Al terminar puedes abrirlo con cualquier
reproductor y se verá fluido (no depende de la velocidad de análisis).

- Ruta sugerida: `data/output/<nombre>_anotado.mp4` (puedes cambiarla).
- No uses como salida el mismo archivo de entrada: la app lo bloquea para no
  sobrescribir el video original.
- Codec: MPEG-4 (`mp4v`), compatible con VLC, Windows Media Player y navegadores.
- Para acelerar más: sube **SKIP FRAMES** (procesa 1 de cada N frames) y baja
  **IMGSZ** a `160` o `320`. La fluidez del video final no cambia.

También puedes hacerlo sin abrir la interfaz:

```bash
python -m scripts.evaluation.analizar_video \
  --video data/raw/video.mp4 \
  --model models/best.pt \
  --output data/output/video_anotado.mp4 \
  --skip 4 --imgsz 320
```

---

## Scripts de entrenamiento y herramientas

Los scripts se organizan por categoría y se ejecutan como módulos desde la raíz:

```bash
# Entrenamiento
python -m scripts.training.train
python -m scripts.training.entrenar_clasificador
python -m scripts.training.entrenar_lstm
python -m scripts.training.finetune

# Preparación de datasets
python -m scripts.datasets.extraer_frames
python -m scripts.datasets.etiquetar_video
python -m scripts.datasets.organizar_recortes

# Evaluación / benchmarks
python -m scripts.evaluation.evaluar_modelos
python -m scripts.evaluation.benchmark
```

Varios scripts aceptan `--help`; revisa el docstring de cada uno. Los que no
usan `argparse` (p. ej. `scripts.training.train`) arrancan directamente con la
configuración definida al inicio del archivo.

---

## Tests

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

La suite usa SQLite en memoria y mockea el modelo YOLO; no requiere GPU ni
descargar pesos.

---

## Estructura del proyecto

```
IA-Dis/
├── app.py                     # Entrada de la aplicación de escritorio
├── src/
│   ├── config.py              # Configuración (pydantic-settings)
│   ├── ai/                    # Detector, OCR y clasificadores
│   ├── core/
│   │   ├── drawing.py         # Dibujo de bboxes, HUD y paneles
│   │   └── geometry.py        # Zonas, bboxes y geofencing
│   ├── database/              # Modelos ORM y repositorios
│   ├── pipeline/
│   │   ├── presencia.py       # Apariciones/desapariciones
│   │   └── runner.py          # Motor de análisis en hilo de fondo
│   └── ui/
│       ├── app.py             # Arranque Qt
│       ├── main_window.py     # Ventana principal (sidebar + páginas)
│       └── pages/             # Dashboard, topología, analizador, etc.
├── scripts/
│   ├── training/              # Entrenamiento de modelos
│   ├── datasets/              # Extracción y etiquetado
│   └── evaluation/            # Evaluación y benchmarks
├── tests/                     # Suite pytest
├── docs/                      # Guías y documentación
├── legacy/                    # Código archivado (API, auth, infra, CLI)
├── cfg/                       # Configuración del tracker
├── data/                      # Datos, videos y base SQLite
├── models/                    # Modelos YOLO (.pt)
└── weights/                   # Modelos LSTM (.pt)
```

`legacy/` conserva el backend FastAPI, autenticación JWT, migraciones Alembic,
Docker y el pipeline CLI anterior. No forma parte de la aplicación actual.
