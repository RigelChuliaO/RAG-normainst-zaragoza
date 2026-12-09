# Fase 3 del RAG: Docker y Postgres (guion para vídeo)

Dec 9, 2026 · @Rigel

## Notas para la IA que hará el vídeo

Este documento cuenta la Fase 3 de un proyecto real para que una IA haga un vídeo explicativo de unos 10 a 15 minutos, en español.

- **Público:** personas que empiezan con RAG y con Docker. Saben algo de Python, pero no han usado contenedores. El autor del proyecto va a impartir un curso sobre RAG y usará el vídeo como material.
- **Tono:** claro y sencillo, como un profesor que lo ha hecho de verdad y cuenta también lo que salió mal. Sin exagerar ni vender.
- **Términos técnicos:** se dicen en inglés, como aparecen en el trabajo real (container, image, volume, lockfile), pero siempre explicados con palabras sencillas la primera vez.
- **Lo que no hay que inventar:** todas las cifras de este documento son reales y medidas. No añadas porcentajes, tiempos ni resultados que no estén aquí.
- **Hilo conductor:** «el mismo sistema, ahora en cajas que funcionan en cualquier ordenador, y una prueba con números de que no se ha roto nada».
- **Ideas para dibujos:** cajas para los contenedores, flechas para cómo se hablan, una pila de capas para la imagen y un almacén fuera de las cajas para los datos que se guardan.

## De qué va este vídeo

En la Fase 3, el asistente RAG pasó de funcionar solo en un portátil a funcionar en cualquier ordenador con una sola orden: `docker compose up`. Y lo hizo sin perder calidad: la evaluación dio lo mismo que antes.

**El proyecto, en dos frases.** Es un asistente que responde preguntas sobre el RITE (Reglamento de Instalaciones Térmicas en los Edificios) y cita el artículo exacto en el que se apoya, para que cada respuesta se pueda comprobar. Todo corre en local: los documentos no salen del ordenador.

**Dónde estaba al empezar la fase.** El RAG ya funcionaba y estaba medido:

- un troceado que respeta los artículos del reglamento (417 trozos o *chunks*);
- un modelo de *embeddings* que convierte cada trozo en un vector de 768 números;
- un almacén de vectores (Chroma) para buscar los trozos más parecidos a la pregunta;
- un modelo de lenguaje pequeño (Qwen de 4B, con Ollama) que redacta la respuesta citando;
- y una evaluación con 42 preguntas de referencia: acertaba el 76 % de las respuestas.

**Qué añade la Fase 3.** Dos cosas:

1. Meter todo el sistema en **contenedores Docker**, para que funcione igual en cualquier máquina.
2. Cambiar el almacén de vectores por una **base de datos de verdad: Postgres con la extensión pgvector**, en un segundo contenedor.

## El problema: «en mi máquina funciona»

Antes de esta fase, el RAG funcionaba porque en el portátil del autor coincidían muchas cosas a la vez. Si alguien clonaba el proyecto, tenía que montarlas todas a mano, y cualquier versión distinta podía cambiar los resultados o romperlo.

Lo que hacía falta tener exactamente igual:

- Python 3.12 en un entorno de conda.
- Las versiones exactas de más de cien librerías (torch, sentence-transformers, chromadb, pymupdf…).
- El modelo de embeddings descargado en una caché (1,1 GB).
- La carpeta con el índice de vectores.
- Ollama escuchando en `localhost`.

**Por qué importa especialmente en IA.** Las librerías de IA son delicadas con las versiones. Una versión nueva de una librería puede cambiar los vectores que calcula el modelo, y entonces la evaluación deja de ser comparable con la anterior. Además, torch existe en versiones con y sin GPU (CUDA), y elegir la equivocada multiplica el tamaño de la instalación.

**La solución: un contenedor.** Docker empaqueta el entorno entero junto al código: el sistema operativo mínimo, Python, las librerías, el modelo y el programa. Así «en mi máquina funciona» pasa a ser «funciona en cualquier máquina que tenga Docker». Docker aparece además en muchas ofertas de empleo de ingeniería de IA, y por eso esta fase era la de mayor retorno del plan.

## Los conceptos de Docker, con analogías

Con siete ideas basta para entender todo lo que se hizo en la fase.

| Concepto | Qué es | Analogía |
| --- | --- | --- |
| **Imagen** (*image*) | Una plantilla de solo lectura: sistema mínimo, Python, librerías, modelo y código | La receta de un plato, o el molde de una galleta |
| **Contenedor** (*container*) | Una imagen en marcha. De una imagen salen tantos contenedores como quieras | El plato cocinado con esa receta; la galleta salida del molde |
| **Capas y caché** (*layers*) | Cada paso de la receta (Dockerfile) se guarda como una capa. Si un paso no cambia, Docker lo reutiliza | Una tarta de pisos: si cambias la decoración de arriba, no rehaces el bizcocho de abajo |
| **Volumen** (*volume*) | Almacenamiento fuera del contenedor que sobrevive cuando el contenedor se borra | Un trastero: el piso se reforma o se derriba, el trastero sigue ahí |
| **Red** (*network*) | Los contenedores de un mismo proyecto se ven entre sí y se llaman por su nombre | Una centralita interna: llamas a «db» por su extensión, no por su número de fuera |
| **Puerto** (*port*) | Abre un servicio del contenedor hacia tu ordenador (por ejemplo, la web en el 8501) | Una ventanilla que da a la calle |
| **Variables de entorno** | Configuración que se da desde fuera, sin tocar el código | El termostato: el mismo radiador, distinta temperatura según la casa |

**La idea más importante:** al borrar un contenedor se pierde todo lo que escribió dentro de él. La imagen sigue intacta, y los volúmenes también. Por eso los datos que hay que conservar (la base de datos) van siempre en un volumen.

**Un detalle de Windows: WSL2.** Los contenedores son programas de Linux y comparten el núcleo (*kernel*) de Linux. Windows no lo tiene, así que Docker Desktop usa WSL2: una máquina virtual ligera de Linux que Windows gestiona sola. Los contenedores corren dentro de ella.

**Docker compose.** Cuando hay varios contenedores, `docker-compose.yml` los describe todos en un fichero: qué servicios hay, con qué imagen, qué variables, qué volúmenes y qué puertos. Con `docker compose up` se levanta el sistema entero. Es la diferencia entre dar las instrucciones de palabra cada vez o tenerlas escritas en un plano.

## Los pasos de la fase

La fase se hizo en seis pasos, siempre con la misma regla: **un cambio cada vez, y comprobar antes de seguir**. Primero se metió en Docker el RAG tal como estaba, y solo cuando funcionaba igual se cambió la base de datos. Si se cambian dos cosas a la vez y algo sale distinto, no se sabe cuál de las dos ha sido.

### Paso 1. Congelar las versiones: el lockfile

**Qué se hizo.** Un fichero, `requirements.lock`, con la versión exacta de cada librería: 121 paquetes, contando las dependencias de las dependencias.

**Cómo.** Con la herramienta `pip-compile`, ejecutada dentro de un contenedor de Linux para que las versiones fueran las correctas para Linux, que es donde vivirá la imagen. Como guía se usaron las versiones que ya tenía instaladas el portátil, las mismas con las que se midió la evaluación.

**Por qué.** Sin lockfile, cada vez que se construye la imagen se instala «lo último» de cada librería, y dentro de tres meses podría dar otros resultados. Una analogía: el lockfile es la lista de la compra con marca y tamaño exactos, no «compra harina».

**Un detalle clave.** torch, la librería de redes neuronales, se fijó en su versión **solo CPU**. La versión con GPU habría añadido varios gigas a la imagen sin aportar nada, porque los embeddings ya se calculaban en CPU.

### Paso 2. La receta de la imagen: el Dockerfile

**Qué se hizo.** Un `Dockerfile`, la receta que construye la imagen, con las capas ordenadas de lo que menos cambia a lo que más:

1. El sistema base: Debian mínimo con Python 3.12, fijado a una versión exacta.
2. Las librerías del lockfile: la capa más lenta, unos minutos.
3. El modelo de embeddings (1,1 GB), descargado una vez dentro de la imagen.
4. El código del proyecto, que es lo que más cambia.

**Por qué ese orden.** Gracias a la caché de capas, cambiar una línea de código solo rehace la última capa: segundos en lugar de minutos. Si el código se copiara antes que las librerías, cada cambio reinstalaría torch entero.

**Tres decisiones más.**

- **El modelo va dentro de la imagen.** Así el sistema arranca al momento y sin internet, y la imagen contiene todo lo necesario para dar siempre el mismo resultado.
- **La aplicación no se ejecuta como administrador (root)** sino con un usuario sin privilegios. Si alguien encontrara un fallo, tendría el mínimo poder dentro del contenedor.
- **Un `.dockerignore` con lista blanca:** se excluye todo y solo se permite lo necesario. Como el repositorio es público, así nunca se cuelan en la imagen contraseñas, el PDF de la normativa ni la base de datos.

**Comprobación.** La misma pregunta dentro y fuera de Docker devolvió los mismos cinco trozos, en el mismo orden y con las mismas puntuaciones.

### Paso 3. Hablar con el modelo de lenguaje desde dentro

**El problema.** Ollama, que ejecuta el modelo de lenguaje, se quedó **fuera de Docker**, en Windows, para usar la tarjeta gráfica sin complicaciones. Pero el código tenía escrito `localhost` para llegar a él, y **dentro de un contenedor, `localhost` es el propio contenedor**, no el ordenador.

**Qué se hizo.** El código pasó a leer la dirección de una variable de entorno, `LLM_BASE_URL`. En el portátil vale `localhost`, y dentro de Docker vale `host.docker.internal`, el nombre que Docker da al ordenador anfitrión.

**Por qué.** Es una regla clásica: la configuración que cambia entre entornos va en el entorno, no en el código. El mismo programa funciona en los dos sitios sin tocarlo, y el día de mañana serviría igual contra un servicio en la nube cambiando solo la dirección.

### Paso 4. El sistema en un fichero: docker compose

**Qué se hizo.** Un `docker-compose.yml` con los servicios del sistema. Por petición del autor, se incluyó también la interfaz web de prueba (hecha con Streamlit), que enseña los trozos recuperados, el prompt y la respuesta.

- **ui:** la interfaz web, en `localhost:8501`.
- **app:** la herramienta de línea de órdenes, para preguntar, cargar documentos y evaluar.
- **db:** la base de datos (paso 5).
- **pgadmin:** un visor web opcional de la base de datos, que solo arranca si se pide.

**Por qué.** Sin compose, cada orden llevaba todos los parámetros escritos a mano: variables, carpetas, puertos. Era largo, fácil de equivocar y no quedaba guardado. Con compose, la configuración queda escrita, versionada en el repositorio, y el sistema se levanta con `docker compose up`.

### Paso 5. Un segundo contenedor: Postgres con pgvector

**Qué se hizo.** Un contenedor con Postgres 18 y la extensión pgvector, que añade a Postgres un tipo de columna para guardar vectores y buscar por parecido.

- **La contraseña va en un fichero `.env`** que nunca se sube al repositorio. Si falta, el sistema se para con un mensaje claro en lugar de arrancar con una contraseña vacía.
- **Los datos van en un volumen con nombre**, así que sobreviven aunque se borre el contenedor. Se comprobó con una tabla de prueba: el dato seguía ahí después de borrar y volver a crear el contenedor.
- **El puerto de la base se abre solo para el propio ordenador**, no para toda la red de casa u oficina.
- **Un *healthcheck*** comprueba cada cinco segundos que Postgres acepta conexiones. La aplicación espera a que diga «estoy listo» antes de arrancar, porque un contenedor arrancado no es lo mismo que una base de datos lista.

### Paso 6. Migrar el almacén de vectores

**Qué se hizo.** Se pasaron los 417 trozos con sus vectores desde Chroma a una tabla de Postgres.

- **Se copiaron los vectores tal cual, sin recalcularlos.** Así solo cambiaba el almacén, y cualquier diferencia en los resultados sería culpa del almacén.
- **Una tabla por modelo de embeddings**, con una columna de 768 números. Postgres rechaza cualquier vector de otro tamaño, así que es imposible mezclar por error vectores de modelos distintos.
- **Los datos de cada trozo (documento, artículo, página…) van en columnas normales**, para poder filtrar con SQL, por ejemplo «solo los artículos de tal documento».
- **La búsqueda es exacta.** Postgres compara la pregunta con los 417 trozos uno a uno y ordena. Con tan pocos trozos tarda milisegundos y siempre da el mismo resultado. (El porqué de esta decisión está en la sección de resultados.)
- **El resto del sistema no se enteró del cambio.** Los dos almacenes tienen la misma «ventanilla» (las mismas funciones), y una variable, `VECTOR_STORE`, elige cuál usar. Es como cambiar de proveedor sin cambiar el enchufe.

## La prueba final: ¿da lo mismo que antes?

Sí. Con todo dentro de Docker y la base de datos nueva, la evaluación de 42 preguntas dio los mismos resultados que antes de migrar. La única diferencia fue a mejor, y tiene una explicación concreta.

**Cómo se comparó.** No basta con preguntar una vez y mirar. Se usaron las 42 preguntas de referencia que el proyecto creó en la Fase 2, y se compararon dos ejecuciones hechas **el mismo día y sobre los mismos datos**, cambiando solo el almacén:

| Medida | Antes: Chroma | Después: Postgres + pgvector, en Docker |
| --- | --- | --- |
| Listas de resultados idénticas (hasta 10 trozos por pregunta) | — | 42 de 42 |
| Encuentra el artículo correcto entre los 5 primeros (hit@5) | 0,89 | 0,89 |
| Calidad del orden: 1 si el correcto sale el primero, 0,5 si sale segundo… (MRR) | 0,72 | 0,72 |
| Respuestas correctas del asistente completo | 0,76 (medición inicial) | 0,79 |
| Respuestas inventadas cuando el reglamento no dice nada | 0 de 6 | 0 de 6 |

**Por qué se comparó el mismo día.** Chroma usa una búsqueda *aproximada* (un índice llamado HNSW). Es muy rápida con millones de vectores, pero no garantiza encontrar siempre el más parecido. En la fase anterior pasó algo curioso: la definición de una palabra del reglamento («met», una unidad de actividad física) aparecía un día en los resultados y al siguiente no, con el mismo código. Comparar con mediciones de otros días habría mezclado ese ruido con el efecto de la migración.

**De dónde sale la mejora de 0,76 a 0,79.** De una sola pregunta, justo la de «met». La búsqueda exacta de Postgres encuentra siempre esa definición, el modelo la recibe y responde bien. No es que el sistema sea más listo: es que **la medida ya no depende del día**. Las otras 41 preguntas dieron el mismo resultado, y 32 de las 42 respuestas salieron idénticas palabra por palabra.

**La prueba de verdad: como si alguien clonara el proyecto.** Al final se rehízo todo desde cero dentro de Docker: leer el PDF, trocear, calcular los vectores, cargar la base de datos y evaluar. Salieron otra vez 417 trozos y las mismas 42 listas de resultados. Esa es la promesa de la fase: con el PDF y `docker compose up`, el sistema funciona entero en otra máquina.

## Tropiezos reales y lo que enseñaron

Casi todos los errores de la fase fueron el mismo, con distintas caras: **`localhost` depende de dónde estés**. Contarlos ayuda a quien empieza, porque son justo los que se va a encontrar.

- **La interfaz no respondía desde el navegador.** Streamlit, por defecto, solo acepta conexiones de su propia máquina, que dentro de Docker es el contenedor. Hubo que decirle que escuchara en todas las direcciones (`0.0.0.0`). Es la trampa de `localhost` al revés.
- **Tres direcciones para la misma base de datos.** La aplicación llega a Postgres como `db` (el nombre del servicio), a Ollama como `host.docker.internal`, y un programa instalado en Windows llega a ese mismo Postgres como `localhost`. Misma base, distinta dirección según desde dónde se mire.
- **Las órdenes cambian según la terminal.** En PowerShell la carpeta actual se escribe `${PWD}`, y en la consola clásica de Windows, `%cd%`. Docker interpretó una de ellas como el nombre de un volumen y dio un error. Compose lo resuelve: dentro del fichero, las rutas son relativas (`./chroma`) y valen en cualquier terminal.
- **El usuario de la base de datos no era el de los ejemplos.** El autor puso su propio usuario en el `.env`, y las órdenes de ejemplo con el usuario `rag` fallaban. Lección: la base de datos crea el usuario **solo la primera vez**, con el volumen vacío. Cambiarlo después en el `.env` no cambia nada.
- **La ruta de los datos cambió en Postgres 18.** Casi todos los tutoriales montan el volumen en `/var/lib/postgresql/data`, pero desde la versión 18 la ruta correcta es `/var/lib/postgresql`. Con la ruta antigua, el contenedor ni siquiera arranca. Los valores por defecto y los tutoriales antiguos son una trampa recurrente.
- **Unas comillas cambiaron los resultados.** En la interfaz, la misma pregunta dio puntuaciones un poco distintas que en la terminal. La causa: se pegó la pregunta con comillas. En la terminal, las comillas solo sirven para agrupar y desaparecen; en la interfaz forman parte del texto, y el modelo convierte en vector también las comillas. Se apuntó como mejora futura: limpiar la pregunta antes de buscar.
- **La primera respuesta tardó 83 segundos.** No era culpa de Docker. Ollama descarga el modelo de la memoria tras unos minutos sin uso, y la primera petición incluye volver a cargarlo. La segunda tardó 19 segundos, lo normal.

**La actitud que hay detrás.** Cada diferencia se investigó hasta entender de dónde salía antes de darla por buena. Esa es la diferencia entre «parece que funciona» y «sé por qué funciona».

## Las decisiones y por qué

Cada decisión de la fase tiene un motivo concreto. La más importante está escrita como ADR-010 en el registro de decisiones del proyecto.

| Decisión | Alternativa descartada | Por qué |
| --- | --- | --- |
| Primero meter el RAG tal cual en Docker; después cambiar la base de datos | Hacer las dos cosas a la vez | Si algo sale distinto, se sabe qué lo ha causado. Un cambio cada vez |
| Lockfile con las versiones ya probadas, resuelto para Linux | Instalar «lo último», o copiar la lista del portátil de Windows | Las mismas versiones que la evaluación, pero adaptadas al sistema de la imagen |
| torch solo CPU | torch con GPU (CUDA) | Los embeddings ya iban en CPU; la versión con GPU añade gigas sin aportar nada |
| El modelo de embeddings dentro de la imagen | Descargarlo en un volumen al arrancar | Arranca al momento y sin internet, y la imagen da siempre el mismo resultado |
| Ollama fuera de Docker, en Windows | Ollama también en un contenedor | Usa la GPU sin pelearse con drivers dentro de Docker; no aporta nada al aprendizaje del RAG |
| Configuración por variables de entorno | Direcciones escritas en el código | El mismo código funciona en el portátil, en Docker o contra la nube |
| Contraseña en `.env`, fuera del repositorio | Escribirla en `docker-compose.yml` | El repositorio es público |
| Usuario sin privilegios y lista blanca de ficheros | Ejecutar como administrador y copiarlo todo | Menos poder si hay un fallo; nada sensible dentro de la imagen |
| Postgres + pgvector | Seguir con Chroma, o una base vectorial especializada | SQL completo para filtrar (Fase 5), un servidor que comparten varios servicios, y Postgres es habitual en empresas |
| Búsqueda exacta, sin índice aproximado | Índice HNSW, como Chroma | Con 417 trozos tarda milisegundos y siempre da el mismo resultado: la métrica deja de bailar |
| Copiar los vectores sin recalcularlos | Volver a calcularlos al migrar | Solo cambia el almacén; cualquier diferencia sería culpa suya |
| Una tabla por modelo, con vectores de tamaño fijo | Una tabla para todo | La base de datos impide mezclar modelos por error |
| Visor pgAdmin opcional (solo arranca si se pide) | Que arranque siempre | Es una herramienta para mirar, no parte del sistema |

## Cuándo NO hace falta todo esto

Un buen ingeniero sabe cuándo una herramienta sobra. El propio proyecto lo reconoce: con 417 trozos, **ninguna base de datos vectorial es necesaria**.

- **Docker sobra** para un script que solo usas tú, en tu ordenador. Tiene un coste: en Windows hay una máquina virtual por debajo, ocupa disco y es una capa más que entender cuando algo falla. Compensa cuando otra persona u otra máquina tiene que ejecutar lo mismo, o cuando hay varios servicios que se hablan.
- **Docker compose sobra** para un único contenedor que lanzas de vez en cuando. Compensa con varios servicios o con una configuración que quieres dejar escrita.
- **Una base de datos vectorial sobra** con unos cientos o miles de vectores consultados por un solo programa. Una matriz en memoria (NumPy) busca exacto y al instante. El proyecto lo comprobó: su búsqueda «a mano» con NumPy da exactamente lo mismo que Postgres.
- **Postgres compensa** cuando la empresa ya lo usa, cuando la búsqueda se combina con filtros de SQL, o cuando varios servicios comparten los datos. Con decenas de millones de vectores y mucho tráfico entran las bases vectoriales especializadas.
- **La búsqueda aproximada (HNSW) compensa** cuando hay tantos vectores que comparar con todos es lento. Con pocos, la exacta es igual de rápida y además estable.

Entonces, ¿por qué se hizo? Por lo que aporta como aprendizaje y para las siguientes fases: un segundo servicio real, Postgres (que piden muchas ofertas de empleo) y SQL para la búsqueda híbrida de la Fase 5.

## Cierre: la fase en 90 segundos

El asistente RAG funcionaba en un portátil porque allí coincidían unas versiones exactas, un modelo descargado, una carpeta con el índice y Ollama en `localhost`. En la Fase 3 se empaquetó todo en contenedores Docker. Primero se congelaron las versiones en un lockfile. Después se escribió una imagen con capas ordenadas para que cambiar el código cueste segundos, y el modelo de lenguaje se dejó fuera para usar la tarjeta gráfica.

Luego se añadió un segundo contenedor con Postgres y pgvector, y se migraron los vectores sin recalcularlos, para que solo cambiara el almacén. La prueba, con las 42 preguntas de referencia y el mismo día: los mismos resultados, 42 de 42. La única diferencia fue una pregunta que la búsqueda aproximada perdía algunos días; con búsqueda exacta ya no se pierde nunca.

La lección más repetida: dentro de un contenedor, `localhost` no es tu ordenador. Y la más importante: una métrica solo sirve si no cambia de un día para otro.

**Lo que viene: Fase 4.** Una API con FastAPI y esquemas validados con Pydantic, para que otros programas puedan preguntar al asistente. La interfaz web pasará a llamar a esa API, como un tercer servicio más del mismo `docker compose up`.
