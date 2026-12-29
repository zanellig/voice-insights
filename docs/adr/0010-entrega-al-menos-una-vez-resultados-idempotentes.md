# Entrega al menos una vez con resultados idempotentes

Toda cola con reintentos puede entregar un mensaje más de una vez, así que el Jobs API guarda cada resultado por `(job_id, paso)` e ignora los duplicados. Un Job nunca avanza dos veces ni guarda dos Transcripts. Se reintenta con espera creciente: 2 veces para transcribir y 3 para analizar. Los errores permanentes (audio corrupto, idioma no soportado) no se reintentan. Al agotar los reintentos, el Job pasa a `failed` con el error guardado.

## Consequences

- Los workers tienen que poder repetir un paso sin efectos externos: solo publican en `results`.
- Un resultado cuenta solo si su Job está esperando ese paso. El Jobs API lo revisa con el Job bloqueado, antes de guardar nada: un mensaje repetido, adelantado, tardío o enviado al Job equivocado no termina el Job, no revierte una falla y no libera un lugar del cupo. Un Transcript cuyo `tenant_id` no es el de su Job también se ignora.
- La base exige unicidad sobre `(job_id, paso)`. Eso hace cumplir la regla aunque haya varias réplicas del API consumiendo `results`.
