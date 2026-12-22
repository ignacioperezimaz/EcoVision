# EcoVisión · Reciclaje en el aula

*README realizado mediante IA*

EcoVisión es un proyecto de visión artificial desarrollado en CEBANC. Usa una cámara para reconocer residuos y papeleras y comprobar si cada residuo acaba donde corresponde. La interfaz web permite probar el modelo con imágenes, vídeos y la webcam, y llevar un recuento por papelera.

## Qué detecta

Entrenamos un **RF-DETR Nano** en Roboflow con seis clases: tres tipos de residuos y sus tres papeleras.

| Residuo | Papelera correcta | Etiqueta de la papelera |
| --- | --- | --- |
| Papel | Azul | `papelera_azul` |
| Envases | Amarilla | `papelera_amarilla` |
| Resto | Negra | `papelera_negra` |

## Cómo ejecutarlo en local

Necesitas **Python**, **Git** y **Git LFS**. Para probar el modo en directo también necesitas una webcam. Los pesos del modelo se guardan en Git LFS.

Clona el repositorio y descarga los pesos:

```bash
git lfs install
git clone https://github.com/ignacioperezimaz/EcoVision.git
cd EcoVision
git lfs pull
cd yolo-web
```

En **Windows PowerShell**, desde `yolo-web`:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

En **macOS o Linux**, desde `yolo-web`:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Abre la dirección que aparece en la terminal. La aplicación intenta usar primero **http://localhost:8501** y elige otro puerto si está ocupado. La primera carga puede tardar un poco mientras se prepara el modelo.

Si hay un error al cargar `weights.pt` y el archivo ocupa apenas unos bytes, ejecuta `git lfs pull` desde la carpeta del repositorio. El archivo completo ocupa unos **121 MB**.

## Cómo probar la web

| Modo | Qué puedes hacer |
| --- | --- |
| **Imagen** | Cargar una foto propia o elegir una imagen de la galería del proyecto. |
| **Vídeo** | Cargar un vídeo y ver las detecciones en sus fotogramas. |
| **Cámara** | Ver las detecciones de la webcam en directo y ajustar la confianza mínima. |
| **Contador** | Registrar entradas y salidas por papelera con la webcam o un vídeo y descargar la sesión en CSV. |

Para una primera prueba, abre **Imagen** y elige `test_03` en la galería para ver las tres papeleras. En modo **Automático**, la web intenta asignar el residuo a una papelera detectada. También puedes elegir manualmente la papelera si queda fuera del encuadre.

### Cómo funciona el contador

1. Abre **Contador** y utiliza la cámara o selecciona **Usar vídeo**.
2. Marca los dos extremos de la boca de cada papelera en este orden: **azul, amarilla y negra**. Esos puntos forman la línea gruesa. La web dibuja una línea fina por encima.
3. Cuando el residuo cruza hacia abajo la línea fina, queda **pendiente**. Al cruzar la línea gruesa, se confirma la entrada y se suma un acierto o un error según la papelera.
4. Si se retira un residuo, el recorrido inverso registra una salida y el contador descuenta una unidad cuando hay un residuo de esa clase registrado. Puedes exportar los eventos con **Descargar CSV**.

Por ejemplo, un envase que entra en la amarilla suma un acierto. El mismo envase en la azul suma un error.

## Datos y limitaciones

Preparamos **171 imágenes** con fotos propias, fotogramas de vídeo e imágenes sintéticas. Reservamos imágenes reales para validación y prueba. El conjunto es reducido y algunas clases tienen menos ejemplos, así que el modelo puede omitir objetos, confundir residuos o marcar algo que no corresponde a ninguna clase. El contador también depende de que el residuo se vea al cruzar la boca de la papelera.

## Estructura del repositorio

| Archivo o carpeta | Contenido |
| --- | --- |
| [`yolo-web/app.py`](yolo-web/app.py) | Servidor Flask e inferencia del modelo. |
| [`yolo-web/config.py`](yolo-web/config.py) | Clases, correspondencia entre residuos y papeleras, y umbrales. |
| [`yolo-web/contador.py`](yolo-web/contador.py) | Sesiones del contador web y registro de eventos en CSV. |
| [`yolo-web/reciclaje_dos_lineas.py`](yolo-web/reciclaje_dos_lineas.py) | Lógica de cruce de líneas y versión de escritorio con OpenCV. |
| [`yolo-web/templates/index.html`](yolo-web/templates/index.html) | Interfaz web. |
| [`yolo-web/static/ejemplos/`](yolo-web/static/ejemplos/) | Imágenes de ejemplo de la galería. |
| [`yolo-web/weights.pt`](yolo-web/weights.pt) | Pesos de RF-DETR Nano almacenados en Git LFS. |
