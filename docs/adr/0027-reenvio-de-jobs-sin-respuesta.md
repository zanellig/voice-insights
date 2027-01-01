# Un Job en curso sin respuesta se vuelve a enviar y, si sigue sin respuesta, falla

Cada paso se envía después del commit, y entre ese commit y el resultado guardado hay varios puntos donde el mensaje se puede perder: el Jobs API se cae antes de enviarlo, Redis no responde, el worker muere, o no logra publicar su resultado. Por eso el Jobs API guarda cuándo envió el paso y cuántas veces. Una tarea periódica vuelve a enviar los Jobs en curso cuyo último envío superó un plazo. Después de 3 reenvíos, el Job pasa a `failed` con un error legible y libera su lugar en el cupo (ADR-0017). Reenviar es seguro porque los workers no tienen efectos externos y solo cuenta el primer resultado de cada paso (ADR-0010).

## Considered Options

- **Outbox en Postgres**: garantiza que el mensaje llegue a Redis, pero no cubre a un worker que muere o que no puede publicar su resultado. El plazo cubre los dos casos con dos columnas.
- **Un mensaje demorado por Job que lo controle al vencer**: vive en el mismo Redis que pudo haber perdido el primero.

## Consequences

- El plazo es de 2 h por defecto (`STEP_DEADLINE_SECONDS`), mayor que el `visibility_timeout` de 1 h (ADR-0019). Son dos relojes independientes: el de Redis corre desde que un worker toma el mensaje y el del Jobs API desde que lo envía. Si el mensaje esperó en la cola, pueden actuar los dos, y la segunda respuesta se ignora. Los reenvíos se configuran con `MAX_RESENDS`.
- Un Job en curso sin hora de envío lo puso en curso un proceso de la versión anterior, antes o después de la migración. Ese envío cuenta como el primero, y el plazo empieza cuando la tarea periódica ve el Job por primera vez: su fecha de creación no sirve, porque incluye la espera por cupo. A cambio, un Job que ya estaba perdido tarda un plazo más en recuperarse.
- `failed` es definitivo. Gana lo primero que se guarda, el resultado o la falla. Lo que llega después se descarta, como cualquier segundo mensaje de un paso (ADR-0010), aunque ya estuviera esperando en `results`: con varios consumidores, el orden de la cola no garantiza el orden en que se guarda.
- El plazo no distingue un mensaje perdido de uno que todavía espera en la cola. Si una cola tarda más de 8 h en vaciarse (el envío y los 3 reenvíos), los Jobs que esperan fallan sin haberse procesado. El cupo por Tenant acota la cola, y el plazo se sube si hace falta.
- Un broker caído no hace fallar `POST /jobs`: el Job ya está guardado, así que el Tenant recibe su `job_id` y el Job se envía cuando vence el plazo.
- El Jobs API suma un proceso `beat` de Celery, uno solo por despliegue. Si hubiera dos, cada Job lo reenvía uno de ellos.
