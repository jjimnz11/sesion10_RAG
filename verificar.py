"""Comprobaciones reales del corpus indexado; no usa respuestas simuladas."""
import json
from rag import ROOT, conectar, recuperar, preguntar, NO_SE

with conectar() as conn:
    rows = conn.execute('''SELECT documento,count(*),min(vector_dims(embedding)),max(vector_dims(embedding))
        FROM sesion10_rag.fragmentos GROUP BY documento ORDER BY documento''').fetchall()
assert len(rows) == 3 and all(r[2:] == (384,384) for r in rows), rows
chunks = recuperar('¿Qué es el aprendizaje automático o Machine Learning?')
assert any(c['pagina'] == 5 and c['documento'] == 'Machine Learning - Bloque 2.pdf'
           and 'experiencia' in c['texto'] for c in chunks), 'No recuperó la definición esperada'
# Ausencia cercana al tema: no basta con rechazar una receta ajena al corpus.
negativo = preguntar('¿Cuánto cuesta en euros la matrícula de este curso de Machine Learning?')
assert negativo['respuesta'] == NO_SE, negativo
salida = {'filas_por_documento': [dict(documento=r[0],chunks=r[1],dimensiones=r[2]) for r in rows],
          'recuperacion_definicion': 'OK: Bloque 2, página 5',
          'negativo_relacionado': negativo}
(ROOT/'verificacion.json').write_text(json.dumps(salida,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(salida,ensure_ascii=False,indent=2))
