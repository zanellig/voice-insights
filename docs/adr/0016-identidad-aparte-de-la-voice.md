# La identidad real se guarda aparte de la Voice y la carga el Tenant

Si la política del Tenant lo permite (ADR-0015), una Voice puede tener una identidad: un nombre o el ID de cliente del Tenant en su propio sistema. Se guarda en una tabla aparte vinculada a la Voice, y la carga el Tenant por la API: el sistema no la deduce. Así, borrar una identidad (por ejemplo, ante un pedido de baja) es borrar una fila sin tocar Voices ni Transcripts, y los Tenants que anonimizan nunca tienen datos en esa tabla.

## Consequences

- La identidad es un dato personal. Está solo en `voice_identities` y en las respuestas de la API a su Tenant sobre esa Voice: no aparece en logs, textos de error, mensajes a los workers ni en la lectura de un Job. Un Postgres que registra los parámetros de las sentencias también la registraría (ADR-0013).
- La Voice de otro Tenant se responde igual que una que no existe.
- Más adelante, el NER puede *sugerir* nombres que se dicen en el audio, y el Tenant los confirma. El NER de pysentimiento solo existe en `es` y `en`.
