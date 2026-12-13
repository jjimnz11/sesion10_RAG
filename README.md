# Sesión 10 · Mini-RAG sobre apuntes de Machine Learning

Entrega de Jesús Jiménez. Un RAG local sobre tres PDF personales de apuntes. Recupera contexto en PostgreSQL + PGVector, lo envía a Ollama y responde con citas verificadas o exactamente **No lo sé**.

## Ejecutar

Requisitos: Python 3.11–3.13, Docker y Ollama. Desde esta carpeta:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
cp .env.example .env
mkdir -p docs_privados
# Coloca tus tres PDF en docs_privados/ (se admiten de 3 a 5).
docker compose up -d --wait
ollama pull llama3.1
# Ollama debe estar abierto; alternativamente: ollama serve
python rag.py ingestar
python rag.py preguntar '¿Qué es el aprendizaje automático o Machine Learning?'
python rag.py preguntar '¿Cuál es la receta de la tortilla de patatas?'
python rag.py ejemplos
python -m unittest -v
```

La primera carga de embeddings puede descargar unos 470 MB; las preguntas y los apuntes se procesan en local. `ejemplos` ejecuta las dos preguntas, comprueba los resultados y guarda las respuestas reales en `ejemplos.json`. La ingesta genera `ingesta_resumen.json` con recuentos y huellas SHA-256, sin volcar el corpus.

En el equipo de desarrollo, `.env` reutiliza el PostgreSQL de la sesión 9 en el puerto 5549. El Compose incluido permite reproducirlo de forma independiente en el puerto 5550. No hay que arrancar ambos para usar esta entrega. No se modifican las tablas de la sesión anterior: todos los datos nuevos se guardan en el esquema `sesion10_rag`.

## Documentos y privacidad

Corpus utilizado: `Machine Learning - Bloque 1.pdf`, `Machine Learning - Bloque 2.pdf` y `Machine Learning - Bloque 3.pdf`. Las diapositivas de RAG y los documentos ficticios del profesor no forman parte del corpus.

Los apuntes no se distribuyen en Git. `.gitignore` excluye PDF, `docs_privados/`, credenciales, cachés, entornos, volcados y archivos comprimidos. Los textos y embeddings quedan en PostgreSQL local. Solo se incluyen las citas breves necesarias en las dos respuestas de ejemplo; no se publica una extracción completa. El comando `recuperar` muestra fragmentos en la terminal para depuración: no publiques esa salida completa.

Un clon no contiene los apuntes: quien lo evalúe debe aportar los documentos autorizados en `docs_privados/` y ejecutar la ingesta. El repositorio permite utilizar cualquier conjunto de 3–5 PDF con texto extraíble.

Antes de compartir:

```bash
git ls-files '*.pdf' '*.PDF' '.env' 'docs_privados/*'
# La salida debe estar vacía.
git check-ignore docs_privados/*.pdf .env
```

`.gitignore` evita nuevas incorporaciones; no elimina material que alguien haya añadido con `git add -f` o incluido previamente en el historial.

## Pipeline

1. **Ingesta y chunking.** `pypdf` lee cada página, normaliza espacios y corta en ventanas de hasta 500 caracteres con hasta 75 de solapamiento. Cada fragmento conserva nombre del documento y página física del PDF (empezando en 1). El corte se acorta si supera los 128 tokens del modelo, contando tokens especiales. No se mezclan páginas.
2. **Embeddings y almacenamiento.** `paraphrase-multilingual-MiniLM-L12-v2`, revisión fijada, genera vectores normalizados de 384 dimensiones. Se guardan con texto y procedencia en `sesion10_rag.fragmentos`. La ingesta completa se reemplaza dentro de una transacción: no duplica filas y un fallo no deja una carga parcial.
3. **Recuperación.** La pregunta usa el mismo modelo y revisión. PGVector ordena por distancia coseno (`<=>`) y devuelve los cuatro vecinos más próximos. Para este corpus pequeño se usa búsqueda exacta, sin un índice aproximado HNSW; los vectores están almacenados e indexados como corpus consultable en PGVector.
4. **Contexto y modelo.** Los fragmentos con distancia ≤ 0,65 se envían a `llama3.1` local, con temperatura 0. Este umbral inicial es configurable, no una probabilidad ni una garantía de relevancia. El prompt exige usar solo los documentos y tratar cualquier instrucción dentro de ellos como datos.
5. **Respuesta y abstención.** El modelo selecciona una o dos citas literales en JSON. Python verifica que cada cita pertenece al fragmento señalado y añade la referencia. Sin contexto suficiente, sin citas o con citas inválidas: `No lo sé`. Los fallos de conexión se muestran como errores, no se confunden con ausencia de información.

La salida extractiva es deliberada: permite comprobar que todas las palabras de la respuesta están en los documentos. Aun así, una cita auténtica puede ser irrelevante: estas dos pruebas no garantizan todos los casos posibles. El umbral debe ajustarse con más preguntas si se amplía el corpus. No hay memoria conversacional ni conocimiento externo.

## Comprobar la recuperación

```bash
python rag.py recuperar '¿Qué es el aprendizaje automático o Machine Learning?'
```

Muestra texto, documento, página y distancia de los cuatro resultados. `ejemplos.json` conserva solo procedencia y distancias junto a las respuestas, evitando publicar todos los fragmentos. Las páginas con ilustraciones o texto incrustado en imágenes pueden aportar solo cabeceras: esta versión no realiza OCR. `ingesta_resumen.json` señala páginas sin texto, pero no detecta automáticamente contenido parcial en imágenes.

## Archivos

- `rag.py`: ingesta, almacenamiento, recuperación, generación y comandos.
- `test_rag.py`: pruebas de citas inventadas, abstención, formato inválido y límites de chunking.
- `compose.yaml` y `.env.example`: configuración reproducible.
- `requirements-lock.txt`: versiones instaladas en la ejecución comprobada.
- `ejemplos.json`: dos preguntas y respuestas reales con procedencia y distancias.
- `ingesta_resumen.json`: estadísticas reales del corpus.

## Referencias

Adaptación del flujo didáctico del repositorio `rag-chatbot` del profesor y las diapositivas de la sesión 10; implementación propia reducida, sin LangGraph porque el ejercicio mínimo no exige memoria. La mención a “S4” en el enunciado corresponde aquí a la base vectorial trabajada en la sesión 9.

- [PGVector para Python y psycopg](https://github.com/pgvector/pgvector-python)
- [SentenceTransformer: embeddings y límite de secuencia](https://www.sbert.net/docs/package_reference/sentence_transformer/model.html)

## Resultados comprobados · 13 de diciembre de 2026

Tres documentos, 215 páginas y 237 fragmentos (91 + 62 + 84), todos con embeddings de 384 dimensiones y un máximo de 128 tokens. Segunda ingesta: 237 filas, sin duplicados. Seis pruebas unitarias superadas.

### Ejemplo 1

**Pregunta:** ¿Qué es el aprendizaje automático o Machine Learning?

**Respuesta real:**

El aprendizaje automático (Machine Learning) es un campo de estudio y aplicación que implica el desarrollo de algoritmos que aprenden y son capaces de realizar predicciones o tomar decisiones sin estar explícitamente programadas. [Machine Learning - Bloque 1.pdf, p.76]
El Aprendizaje Automático (o Machine Learning) se dedica al estudio de los programas que aprenden a realizar una tarea en base a la experiencia. [Machine Learning - Bloque 2.pdf, p.5]

### Ejemplo 2

**Pregunta:** ¿Cuál es la receta de la tortilla de patatas?

**Respuesta real:**

No lo sé

Comprobación adicional: «¿Cuánto cuesta en euros la matrícula de este curso de Machine Learning?» → **No lo sé**. Esta pregunta sí recupera contexto cercano (distancia mínima 0,4478): es el modelo quien se abstiene al faltar el dato. Evidencia en `verificacion.json`.

`python verificar.py` repite las comprobaciones del corpus original (tres bloques). Si usas otros documentos, adapta sus aserciones y las preguntas de ejemplo.
