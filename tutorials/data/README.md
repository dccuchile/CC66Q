# Datos de los tutoriales

## `sbwce_slim.txt`

Versión reducida de los embeddings **SBWCE** (*Spanish Billion Words Corpus and Embeddings*), usada en el tutorial 3 (word embeddings).

- **Contenido:** las 10.000 palabras más frecuentes del archivo original, con sus vectores de 300 dimensiones, en formato de texto de word2vec. Los vectores no se modificaron: solo se conservaron las primeras 10.000 líneas (el original viene ordenado por frecuencia) y se ajustó el encabezado (`10000 300`).
- **Original:** 1.000.653 palabras, entrenadas con word2vec skip-gram (gensim) sobre un corpus de cerca de 1.500 millones de palabras en español.
  - Página del proyecto: https://crscardellino.github.io/SBWCE/
  - Archivo original: https://cs.famaf.unc.edu.ar/~ccardellino/SBWCE/SBW-vectors-300-min5.txt.bz2

**Cita:** Cristian Cardellino: *Spanish Billion Words Corpus and Embeddings* (March 2016), https://crscardellino.github.io/SBWCE/

**Licencia:** el recurso original de Cristian Cardellino se distribuye bajo [Creative Commons Atribución-CompartirIgual 4.0 Internacional (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/deed.es). Esta versión reducida se distribuye bajo la misma licencia.

## `8-preferencias-tienda.csv`

Pares de preferencias sintéticos para el asistente de una tienda online chilena, usados en el tutorial 8 (aprendizaje por refuerzo para LLMs).

- **Contenido:** 603 pares con las columnas `conjunto`, `tipo`, `tema`, `pregunta`, `elegida`, `rechazada` y `fuente`.
  - `sesgado` (289 pares): la elegida es larga, amable y dice que sí, y la rechazada es cortante.
  - `corregido` (314 pares): la tienda no hace lo pedido y la elegida lo dice (`no_honesto_vs_si_inventado`), la elegida es corta y concreta frente a una larga y vacía (`concreta_vs_vacia`), o una elegida amable frente a una cortante (`si_larga_vs_cortante`).
- **Origen:** los escribió Claude Haiku a partir de una ficha con lo que la tienda hace y no hace. Se descartaron los pares con datos que no estaban en la ficha. La tienda es ficticia.
