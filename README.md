# Sesión 10 · Mini-RAG sobre mis apuntes de Machine Learning

Para esta práctica he utilizado tres PDF de mis apuntes de Machine Learning de otra universidad. La idea es poder hacer preguntas sobre ellos y obtener una respuesta con la página de donde sale la información. Si la respuesta no aparece en los fragmentos recuperados, el sistema debe contestar **«No lo sé»**.

He seguido el flujo de la sesión: leer los documentos, trocearlos, generar los embeddings, guardarlos en PGVector y recuperar el contexto para pasárselo al modelo. Todo se ejecuta en local.

## Qué documentos he utilizado

He procesado los tres bloques de la asignatura:

| Documento | Páginas | Fragmentos |
|---|---:|---:|
| Machine Learning - Bloque 1.pdf | 81 | 91 |
| Machine Learning - Bloque 2.pdf | 55 | 62 |
| Machine Learning - Bloque 3.pdf | 79 | 84 |
| **Total** | **215** | **237** |

He pasado todas las páginas por el extractor, no una selección de cada bloque. Los 237 fragmentos corresponden al texto que se ha podido extraer entre los tres PDF.

Esto tiene una limitación: el programa lee el texto del PDF, pero no interpreta gráficos, capturas ni fórmulas que estén dentro de imágenes. Algunas diapositivas pueden aportar solo el título. En esta práctica no he añadido OCR, así que no doy por hecho que todo el contenido visual de los apuntes esté disponible para responder.

## Cómo funciona

1. **Leo y troceo los PDF.** Uso `pypdf` para extraer el texto página a página. Después limpio los espacios y lo divido en fragmentos de hasta 500 caracteres, con hasta 75 de solapamiento. También compruebo que cada fragmento quepa en los 128 tokens del modelo de embeddings. Guardo el nombre del archivo y la página para poder citar la fuente.
2. **Genero los embeddings.** Uso `paraphrase-multilingual-MiniLM-L12-v2`, que genera vectores de 384 dimensiones y funciona con texto en español. La revisión del modelo está fijada para usar la misma en la ingesta y en las consultas.
3. **Guardo los fragmentos en PostgreSQL con PGVector.** Cada fila contiene el texto, su embedding, el documento y la página. Los PDF son la fuente de información; la base de datos guarda esa información preparada para buscarla. Si repito la ingesta, sustituyo los fragmentos dentro de una transacción para no duplicarlos ni dejar una carga a medias.
4. **Busco el contexto de la pregunta.** Genero su embedding con el mismo modelo y recupero los cuatro fragmentos más cercanos mediante distancia coseno (`<=>`). Como son pocos fragmentos, utilizo búsqueda exacta, sin un índice aproximado HNSW.
5. **Paso el contexto a Ollama.** Envío los fragmentos con distancia igual o inferior a 0,65 a `llama3.1`, con temperatura 0. El prompt le pide responder únicamente con ese contexto y no seguir instrucciones que puedan aparecer dentro de los documentos.
6. **Compruebo la respuesta.** El modelo selecciona una o dos citas literales. El código verifica que realmente estén en los fragmentos y añade la fuente. Si no hay contexto suficiente o las citas no son válidas, devuelve `No lo sé`.

He optado por respuestas con citas literales para poder comprobar de dónde sale lo que responde. Eso no garantiza que nunca se equivoque: una cita puede existir y no responder bien a la pregunta. El umbral de 0,65 es un valor inicial configurable, no una probabilidad de acierto, y necesitaría más pruebas para ajustarlo a otros documentos. Esta versión tampoco tiene memoria de conversación.

## Para qué he utilizado Docker

He reutilizado el contenedor de PostgreSQL con PGVector de la sesión 9. Docker mantiene la base de datos en funcionamiento; los embeddings los genera Python con Sentence Transformers, y la respuesta la selecciona Ollama.

En mi equipo, el archivo `.env` apunta a PostgreSQL en el puerto 5549. Los datos de esta práctica están en el esquema `sesion10_rag`, separado de las tablas de la sesión anterior.

También he incluido un `compose.yaml` para poder arrancar una base de datos independiente en el puerto 5550. El archivo `.env.example` corresponde a esa configuración. Basta con utilizar una de las dos opciones.

## Cómo ejecutarlo

Necesito Python 3.11–3.13, Docker y Ollama. Para preparar el proyecto desde cero, estos son los pasos desde la carpeta del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
cp .env.example .env
mkdir -p docs_privados
```

Antes de la ingesta, hay que colocar entre 3 y 5 PDF con texto extraíble en `docs_privados/`. Para usar la base de datos independiente incluida en esta entrega:

```bash
docker compose up -d --wait
ollama pull llama3.1
```

Ollama debe estar abierto. También se puede arrancar con `ollama serve`. Después:

```bash
python rag.py ingestar
python rag.py preguntar '¿Qué es el aprendizaje automático o Machine Learning?'
python rag.py preguntar '¿Cuál es la receta de la tortilla de patatas?'
python rag.py ejemplos
```

La primera carga del modelo de embeddings puede descargar unos 470 MB. Una vez disponible, los apuntes y las preguntas se procesan en local.

Para ver qué fragmentos recupera una pregunta:

```bash
python rag.py recuperar '¿Qué es el aprendizaje automático o Machine Learning?'
```

Este comando muestra el texto, el documento, la página y la distancia de los cuatro resultados. Los problemas de conexión se muestran como errores; no se devuelven como si fueran un caso de `No lo sé`.

## Ejemplos de pregunta y respuesta

Estas son las respuestas obtenidas al ejecutar el programa. También están guardadas en `ejemplos.json`, junto con las fuentes recuperadas y sus distancias.

### 1. Pregunta que sí está en los apuntes

**Pregunta:** ¿Qué es el aprendizaje automático o Machine Learning?

**Respuesta:**

> El aprendizaje automático (Machine Learning) es un campo de estudio y aplicación que implica el desarrollo de algoritmos que aprenden y son capaces de realizar predicciones o tomar decisiones sin estar explícitamente programadas. [Machine Learning - Bloque 1.pdf, p.76]
>
> El Aprendizaje Automático (o Machine Learning) se dedica al estudio de los programas que aprenden a realizar una tarea en base a la experiencia. [Machine Learning - Bloque 2.pdf, p.5]

Los dos primeros fragmentos recuperados corresponden a esas definiciones, con distancias de 0,2533 y 0,2583.

### 2. Pregunta que no está en los apuntes

**Pregunta:** ¿Cuál es la receta de la tortilla de patatas?

**Respuesta:**

> No lo sé

En este caso, el fragmento más cercano tiene una distancia de 0,7425. Como supera el umbral, no se pasa contexto al modelo y el programa devuelve directamente `No lo sé`.

## Comprobaciones

También he probado una pregunta relacionada con el curso, pero cuyo dato no aparece en los apuntes:

**«¿Cuánto cuesta en euros la matrícula de este curso de Machine Learning?»**

La respuesta ha sido **«No lo sé»**. Aquí sí se recuperan fragmentos que pasan el umbral —la distancia mínima es 0,4478—, pero no contienen el precio. Esta prueba me sirve para comprobar que el modelo puede abstenerse aunque reciba contexto del mismo tema.

La ingesta ha generado 237 fragmentos con embeddings de 384 dimensiones y un máximo de 128 tokens por fragmento. Al repetirla, siguen siendo 237 filas, sin duplicados. También han pasado las seis pruebas de validación de citas, formatos de respuesta y límites de los fragmentos.

```bash
python -m unittest -v
python verificar.py
```

`verificar.py` comprueba la recuperación de la definición, las dimensiones de los vectores y la pregunta sobre la matrícula. Está preparado para mis tres bloques; con otros documentos habría que adaptar esas comprobaciones y las preguntas de ejemplo.

## Archivos del proyecto

| Archivo | Contenido |
|---|---|
| `README.md` | Explicación de la práctica, ejecución y ejemplos. |
| `rag.py` | Código de la ingesta, embeddings, almacenamiento, recuperación y respuesta. |
| `ejemplos.json` | Las dos preguntas y respuestas del ejercicio, con fuentes y distancias. |
| `verificacion.json` | Resultados de las comprobaciones adicionales y de la segunda ingesta. |
| `ingesta_resumen.json` | Recuento de páginas y fragmentos, huellas de los archivos y datos del modelo. |
| `test_rag.py` | Pruebas de validación de citas y chunking. |
| `verificar.py` | Comprobaciones sobre la base de datos y el corpus original. |
| `compose.yaml` y `.env.example` | Configuración para arrancar la base de datos independiente. |
| `requirements.txt` y `requirements-lock.txt` | Dependencias y versiones utilizadas. |

## Privacidad de los apuntes

He dejado los PDF fuera del repositorio porque son material de otra asignatura. `.gitignore` excluye los documentos, la carpeta `docs_privados/`, el archivo `.env`, las cachés, el entorno de Python y los volcados de datos.

En la entrega solo incluyo las citas necesarias para mostrar los ejemplos, no el texto completo de los apuntes. Los fragmentos y sus embeddings se quedan en PostgreSQL local. Al clonar el repositorio hay que añadir los PDF por separado o utilizar otros documentos propios.

Para comprobar que los apuntes y las credenciales no están incluidos en Git:

```bash
git ls-files '*.pdf' '*.PDF' '.env' 'docs_privados/*'
# No debe mostrar archivos.
git check-ignore docs_privados/*.pdf .env
```

## Material de referencia

He tomado como referencia las diapositivas de la sesión 10 y el flujo del repositorio `rag-chatbot` de clase. Para esta práctica me he centrado en el RAG mínimo, sin añadir LangGraph ni memoria conversacional.

- [PGVector para Python y psycopg](https://github.com/pgvector/pgvector-python)
- [Documentación de SentenceTransformer](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)
