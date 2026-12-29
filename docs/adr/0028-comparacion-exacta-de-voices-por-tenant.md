# Los embeddings de voz se comparan de forma exacta y solo dentro de su Tenant

Para reconocer una voz, el Jobs API compara su embedding con todos los que tiene guardados el Tenant, uno por uno, y con ninguno de otro. No hay índice vectorial. Un índice vectorial de pgvector sobre la tabla completa junta los embeddings de todos los Tenants: los compara entre sí al armarse y en cada búsqueda, y recién después descarta los ajenos. Eso contradice al ADR-0013, y además puede perder coincidencias: con unos 2.000 embeddings ajenos más parecidos, la búsqueda se rinde sin error y una voz conocida empieza una Voice nueva. Reemplaza la parte del ADR-0022 sobre el índice HNSW.

## Considered Options

- **Índice HNSW único con *iterative index scans***: es más rápido con muchos embeddings, pero compara voces de distintos Tenants y puede no encontrar la propia.
- **Una partición con su propio índice por Tenant**: no mezcla Tenants, pero cada alta de un Tenant crea tablas. Es el siguiente paso si un Tenant supera el volumen de abajo.

## Consequences

- El costo crece en proporción a los embeddings del Tenant, no a los del sistema. Con 256 números por embedding y los Tenants mezclados en una tabla de 361.000 filas, cada búsqueda tardó una mediana de 2 ms con 1.000 embeddings, 13 ms con 10.000, 145 ms con 50.000 y 206 ms con 100.000, en una máquina de 4 núcleos de GitHub Actions y con los datos en memoria. Con 20 embeddings por Voice, 100.000 son 5.000 Voices completas. Más allá de eso conviene medir de nuevo.
- Cada búsqueda ocurre dentro de la transacción que guarda el Transcript, una por Speaker, con un lock por Tenant. Mientras dura, otro Transcript del mismo Tenant espera.
- Un índice común por `tenant_id` elige las filas. La consulta materializa las del Tenant antes de comparar, así que agregar un índice vectorial más adelante no cambia qué se compara.
- Los embeddings se guardan con largo 1. La similitud coseno no cambia, y ningún valor queda fuera del rango del tipo `vector`.
