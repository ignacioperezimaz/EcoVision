# EcoVisión · Reciclaje en el aula

**Proyecto de visión artificial — CEBANC**  
Curso de Especialización en Inteligencia Artificial y Big Data.

**Autores:** Ignacio Pérez y Oihan Cabada.

*README realizado con ayuda de IA.*

## 1. Descripción del proyecto

¿Puede una cámara ayudarnos a reciclar mejor?

EcoVisión es un proyecto de visión artificial que utiliza una cámara para reconocer residuos y papeleras, comprobar si cada residuo acaba donde corresponde y registrar los depósitos correctos e incorrectos.

La aplicación dispone de una interfaz web que permite utilizar imágenes, vídeos y la webcam, además de un contador de residuos por papelera.

## 2. Documentación y entregables

| Entregable | Enlace |
|---|---|
| Informe técnico completo | [Informe.pdf](Informe.pdf) |
| Hello World | [Notebook](Hello_world/Hello_World.ipynb) |
| Dataset y etiquetas | [Dataset y entrenamiento](Dataset%20y%20entrenamiento/) |
| Presentación final | [Presentación](presentaciones%2C%20investigaci%C3%B3n%20inicial%20y%20video/EcoVisi%C3%B3n%20Presentaci%C3%B3n%20Final.pdf) |
| Vídeo demostrativo | [Vídeo](presentaciones%2C%20investigaci%C3%B3n%20inicial%20y%20video/EcoVision_video.mp4) |
| Código de la aplicación | [yolo-web](yolo-web/) |
| Registros de pruebas | [Archivos CSV](yolo-web/registros/) |

## 3. Qué detecta EcoVisión

Entrenamos un modelo **RF-DETR Nano** en Roboflow con seis clases: tres tipos de residuos y sus tres papeleras correspondientes.

| Residuo | Papelera correcta | Etiqueta de la papelera |
|---|---|---|
| Papel | Azul | `papelera_azul` |
| Envases | Amarilla | `papelera_amarilla` |
| Resto | Negra | `papelera_negra` |

Inicialmente probamos un modelo YOLO preentrenado de detección de residuos, pero sus clases no se adaptaban a nuestras necesidades. Por ello, decidimos entrenar un modelo con nuestro propio dataset.

## 4. Hello World con YOLO

Antes de desarrollar EcoVisión, realizamos una práctica utilizando YOLO11n preentrenado en COCO.

Probamos tres escenas diferentes:

- Autobús y peatones.
- Salón con diferentes objetos.
- Escena vacía sin objetos.

Comparamos las detecciones utilizando dos umbrales de confianza: **0,25 y 0,50**.

| Escena | Detecciones a 0,25 | Detecciones a 0,50 |
|---|---:|---:|
| Autobús y peatones | 5 | 5 |
| Salón | 13 | 8 |
| Escena vacía | 0 | 0 |

Esta prueba nos permitió comprobar cómo influye el umbral de confianza en las detecciones y analizar falsos positivos.

Para reproducirla, abrir el notebook `Hello_World.ipynb` desde la carpeta `Hello_world`, instalar Ultralytics e importar YOLO antes de cargar el modelo.

[Acceder al Hello World](Hello_world/)

## 5. Dataset

Para entrenar el modelo final utilizamos un conjunto de 171 imágenes, procedentes de fotografías propias, fotogramas de vídeos e imágenes sintéticas.

| Procedencia | Cantidad |
|---|---:|
| Fotografías propias | 29 |
| Fotogramas extraídos de vídeos | 46 |
| Imágenes sintéticas | 96 |
| **Total** | **171** |

Las imágenes fueron etiquetadas mediante Roboflow y exportadas en formato COCO.

### Distribución del dataset

| Partición | Imágenes | Porcentaje |
|---|---:|---:|
| Entrenamiento | 149 | 87,1 % |
| Validación | 15 | 8,8 % |
| Prueba | 7 | 4,1 % |

Las imágenes sintéticas se utilizaron exclusivamente en el conjunto de entrenamiento. Para validación y prueba se reservaron imágenes reales.

### Distribución de etiquetas

| Clase | Cajas etiquetadas |
|---|---:|
| Papel | 85 |
| Envases | 71 |
| Papelera azul | 46 |
| Papelera negra | 43 |
| Resto | 41 |
| Papelera amarilla | 40 |
| **Total** | **326** |

Durante el desarrollo añadimos imágenes de personas sujetando residuos, objetos parcialmente ocultos y papel con diferentes formas para reducir los errores observados.

[Consultar el dataset](Dataset%20y%20entrenamiento/)

## 6. Entrenamiento y resultados

Realizamos tres entrenamientos, ampliando progresivamente el dataset para intentar corregir los errores del modelo.

| Métrica | Prueba 1 | Prueba 2 | Prueba 3 |
|---|---:|---:|---:|
| mAP@50 | 80,8 % | 84,7 % | 87,3 % |
| Precisión | 80,0 % | 87,1 % | 94,1 % |
| Recall | 72,7 % | 81,5 % | 82,0 % |
| F1 | 74,4 % | 83,9 % | 86,3 % |

Estos resultados proceden de los conjuntos de prueba de las distintas versiones del dataset en Roboflow. Por tanto, muestran la evolución observada durante el proyecto, pero no constituyen una comparación controlada sobre un mismo conjunto de validación.

Elegimos RF-DETR Nano por ser una variante ligera que nos permitía realizar la demostración utilizando un portátil.

En nuestro equipo, el procesamiento de una imagen tarda aproximadamente 0,3 segundos.

## 7. Tecnologías utilizadas

| Herramienta | Función |
|---|---|
| Python | Desarrollo de la aplicación y lógica del contador. |
| YOLO11n | Pruebas iniciales de detección de objetos. |
| RF-DETR Nano | Modelo final de detección de residuos y papeleras. |
| Roboflow | Preparación, etiquetado, entrenamiento y evaluación del modelo. |
| OpenCV | Procesamiento de imágenes y versión local del contador. |
| Pillow | Preparación de imágenes para la inferencia. |
| Flask | Servidor de la aplicación web. |
| HTML, CSS y JavaScript | Interfaz de usuario. |
| CSV | Registro de los eventos del contador. |
| GitHub y Git LFS | Almacenamiento y distribución del proyecto y sus pesos. |

## 8. Cómo ejecutar el proyecto

### Requisitos

- Python.
- Git.
- Git LFS.
- Webcam para utilizar el modo en directo.

### Descargar el repositorio

```bash
git lfs install
git clone https://github.com/ignacioperezimaz/EcoVision.git
cd EcoVision
git lfs pull
cd yolo-web
```

### Windows — PowerShell

```powershell
py -m venv .venv

.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe app.py
```

### macOS o Linux

```bash
python3 -m venv .venv

.venv/bin/python -m pip install -r requirements.txt

.venv/bin/python app.py
```

Una vez ejecutado el programa, abrir en el navegador la dirección que aparece en la terminal.

La aplicación intenta utilizar primero:

http://localhost:8501

Si el puerto está ocupado, seleccionará otro automáticamente.

La primera carga puede tardar unos segundos mientras se prepara el modelo.

Si aparece un error relacionado con OpenCV o `cv2`, instalar la dependencia `opencv-python` en el entorno virtual.

### Posibles errores con los pesos

El archivo `weights.pt` ocupa aproximadamente 121 MB y está almacenado mediante Git LFS.

Si el archivo descargado ocupa únicamente unos bytes, ejecutar desde el repositorio:

```bash
git lfs pull
```

## 9. Funcionamiento de la aplicación

La interfaz dispone de cuatro modos:

| Modo | Descripción |
|---|---|
| Imagen | Analiza una fotografía y muestra las detecciones. |
| Vídeo | Procesa los fotogramas de un vídeo. |
| Cámara | Analiza en directo las imágenes de la webcam. |
| Contador | Registra entradas y salidas de residuos mediante dos líneas virtuales. |

También permite ajustar el umbral de confianza y seleccionar qué información se muestra en pantalla.

Para realizar una primera prueba, abrir el modo Imagen y seleccionar `test_03` en la galería.

En modo Automático, la aplicación intenta asignar cada residuo a una papelera detectada. También se puede elegir manualmente una papelera.

## 10. Funcionamiento del contador

El contador utiliza dos líneas virtuales para evitar que un residuo se contabilice simplemente por aparecer cerca de una papelera.

1. Abrir el modo Contador.
2. Activar la webcam o seleccionar un vídeo.
3. Marcar los extremos de las papeleras en este orden: azul, amarilla y negra.
4. El programa dibuja una línea gruesa y una línea fina.
5. Cuando un residuo cruza la primera línea hacia abajo, queda pendiente.
6. Si cruza la segunda línea, se confirma la entrada.
7. Se añade un acierto o un error según la papelera utilizada.

El sistema también permite detectar la retirada de un residuo cuando realiza el recorrido inverso.

Ejemplos:

- Envase depositado en la papelera amarilla: un acierto.
- Envase depositado en la papelera azul: un error.
- Residuo acercado y retirado antes de confirmar la entrada: el contador no aumenta.

Los eventos registrados pueden exportarse mediante el botón **Descargar CSV**.

[Consultar los registros de las pruebas](yolo-web/registros/)

## 11. Estructura del repositorio

```text
EcoVision/
│
├── Hello_world/
│   ├── Hello_World.ipynb
│   └── Imágenes y pesos de YOLO11n
│
├── Dataset y entrenamiento/
│   ├── train/
│   ├── valid/
│   ├── test/
│   └── README.roboflow.txt
│
├── presentaciones, investigación inicial y video/
│   ├── Presentación final
│   ├── Investigación inicial
│   └── EcoVision_video.mp4
│
├── yolo-web/
│   ├── app.py
│   ├── config.py
│   ├── contador.py
│   ├── reciclaje_dos_lineas.py
│   ├── requirements.txt
│   ├── weights.pt
│   ├── registros/
│   ├── static/
│   └── templates/
│
├── Informe.pdf
├── .gitattributes
└── README.md
```

### Archivos principales

| Archivo | Función |
|---|---|
| `app.py` | Servidor Flask e inferencia del modelo. |
| `config.py` | Configuración de clases, papeleras y umbrales. |
| `contador.py` | Gestión de las sesiones y registro de eventos. |
| `reciclaje_dos_lineas.py` | Lógica de cruce de líneas y versión con OpenCV. |
| `templates/index.html` | Interfaz web. |
| `weights.pt` | Pesos del modelo RF-DETR Nano. |

## 12. Limitaciones

EcoVisión es un prototipo educativo y todavía presenta algunas limitaciones:

- Dataset reducido y desbalanceado.
- Elevada proporción de imágenes sintéticas en entrenamiento.
- Conjunto de prueba de solo siete imágenes.
- Ausencia de ejemplos etiquetados de la clase resto en el conjunto de prueba.
- Algunos fotogramas de un mismo vídeo están distribuidos entre distintas particiones, lo que puede afectar a la independencia de la evaluación.
- Posibles errores de detección cuando un objeto está parcialmente oculto.
- Dependencia de la iluminación, el ángulo y la posición de la cámara.
- Velocidad de procesamiento limitada por el hardware.
- Dificultad para seguir varios residuos simultáneamente en una misma papelera.

Llegamos al límite de créditos disponibles en Roboflow, por lo que decidimos priorizar la integración del sistema completo frente a realizar más entrenamientos.

## 13. Privacidad y uso responsable

EcoVisión está diseñado para detectar residuos y papeleras, no para identificar personas.

En nuestro prototipo, las imágenes se procesan localmente y el contador registra información sobre los residuos y los eventos, sin identificar a los usuarios.

Si se implementara en un entorno real, sería necesario limitar el encuadre de la cámara, evitar almacenar imágenes innecesarias y garantizar la privacidad de las personas.

Los datos y las imágenes del dataset deben utilizarse únicamente cuando se disponga de los permisos correspondientes.

## 14. Futuras mejoras

- Ampliar y equilibrar el dataset.
- Realizar nuevas pruebas en diferentes entornos.
- Mejorar la separación de los datos por vídeo y sesión.
- Utilizar un conjunto de prueba independiente y más representativo.
- Mejorar la velocidad de detección.
- Introducir situaciones difíciles para comprobar los límites del modelo.
- Incorporar avisos luminosos o sonoros cuando un residuo se deposite incorrectamente.
- Realizar una prueba piloto en CEBANC para evaluar su utilidad.

## 15. Autores

**Ignacio Pérez y Oihan Cabada**

Curso de Especialización en Inteligencia Artificial y Big Data.

CEBANC — 2026.

Proyecto académico de la asignatura de Sistemas de Aprendizaje Automático.
