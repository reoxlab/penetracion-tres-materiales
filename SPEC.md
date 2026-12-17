# SPEC — Penetración en tres materiales v1.0.0

## Contexto

Vídeo Reox Lab sobre la misma pregunta del reel, con la física
honesta que JAX-FEM sí puede calcular: un mismo punzón, un mismo
grosor de placa y tres materiales (titanio, aluminio y
policarbonato). NO es un impacto balístico: es una prueba de
penetración lenta (indentación cuasi-estática). El punzón baja
despacio, la placa se deforma, y al retirar el punzón queda la
abolladura permanente. Los tres materiales responden distinto por
la misma física del reel: módulo elástico, límite elástico y
ductilidad.

Referencia interna (SOLO en SPEC/README internos, NUNCA en el vídeo
ni en el texto de publicación): reel de Instagram de «NEURA |
Soluciones Académicas y CAD/CAE» (@neurasoluciones, México),
https://www.instagram.com/reel/De9sD0ZRoZJ/, publicado el 26 oct
2026, ~6.600 «Me gusta». Simulación de impacto balístico en ANSYS
Explicit Dynamics: proyectil de plomo de pistola 9 mm contra una
placa de titanio, aluminio y policarbonato, mismo grosor. PROHIBIDO
cualquier leyenda de crédito («Inspirado en…», «de [autor]»,
enlace al original) en el vídeo o en el texto de publicación.

Repo: `/home/rixuko/penetracion-tres-materiales` (rama `dev`,
remoto `origin` Gitea `fpena/penetracion-tres-materiales`). GitHub
público: `reoxlab/penetracion-tres-materiales`. **Los repos NO
existen todavía: se crean cuando llegue el turno del vídeo y cada
uno necesita su sí expreso DESPUÉS de su aviso de control de
riesgo; la aprobación de agendar no es ese sí.**
**Publicación: jueves 1 de abril de 2027, 19:00 CST, en las
5 redes** (Facebook, Instagram, Threads, YouTube, X). Primer hueco
libre tras la serie «Piensa recursivo» (termina mié 31 mar).

## Física y números (medidos por la simulación, no impuestos)

### Lo que NO se hace (y por qué)

- **No hay impacto balístico.** JAX-FEM es FEM implícito
  cuasi-estático: no tiene dinámica explícita, ni solucionador de
  contacto con penetración, ni erosión de elementos, ni plasticidad
  de alta velocidad de deformación (Steinberg-Guinan /
  Johnson-Cook). El reel es territorio de ANSYS Explicit Dynamics
  / LS-DYNA. Decirlo así en el vídeo y en la descripción: «prueba
  lenta, no un disparo».
- **No hay contacto.** JAX-FEM no tiene solucionador de contacto.
  La simplificación, DECLARADA en el SPEC, en el README y en el
  vídeo (fase 3–10 s, una línea): el contacto se sustituye por
  **desplazamiento prescrito** en los nodos de la cara superior
  dentro del radio de contacto (r ≤ 4,5 mm), siguiendo el perfil
  de la punta del punzón. Es el mismo patrón del ejemplo
  `thin_plate.py` (desplazamiento en forma de cuenco impuesto en
  la cara superior, con descarga después).
- **El policarbonato no se perfora en nuestro modelo.** El modelo
  J2 es una aproximación de primer orden para un polímero (ver
  abajo). La placa se flexiona mucho y queda deformación
  permanente, pero no hay agujero. El vídeo lo dice: a diferencia
  del reel, aquí la placa no se perfora.

### Montaje (valores de referencia; FIJAR en el repo y re-medir todo)

- Placa cuadrada de 100 × 100 mm, grosor **6 mm** (fijo en el
  repo; el grosor del reel no es legible, el nuestro sí se dice).
- Punzón con perfil de proyectil 9 mm: diámetro 9 mm, punta
  ojival (definir la función del perfil en el repo: ojiva exacta
  o casquete esférico; ver «Dudas abiertas»).
- Bordes de la placa empotrados (todos los grados de libertad
  fijos en las cuatro caras laterales).
- Malla HEX8 uniforme 40 × 40 × 4 (6.400 celdas) como referencia;
  afinar hacia el centro si el código lo permite.
- Carga en ~10 pasos hasta 3 mm de profundidad (la mitad del
  grosor) y descarga en 5 pasos, como el patrón de `thin_plate.py`
  (carga y descarga en `scales`).
- Modelo material: plasticidad J2 en deformaciones finitas con
  endurecimiento isótropo, clase `Plasticity` de
  `applications/finite_plasticity/model.py` (K, G, H1, sig0 hoy
  fijos en el código: HAY QUE parametrizarlos por material).
  El `thin_plate.py` advierte que el método de búsqueda lineal
  (line search) es obligatorio.
- Ancla en el repo JAX-FEM de Magi (`/home/rixuko/jax-fem/`):
  `applications/finite_plasticity/thin_plate.py` +
  `applications/finite_plasticity/model.py` (placa delgada
  10 × 10 × 0,25 a la que se impone un cuenco y se descarga; la
  deformación permanente queda visible) y el tutorial
  `docs/source/learn/plasticity/example.ipynb` (plasticidad J2).
  No hay un ejemplo de indentación en JAX-FEM: este caso se diseña
  adaptando `thin_plate.py` (cambiar el cuenco por el perfil del
  punzón y los parámetros por material).

### Propiedades de referencia (verificar contra una fuente estándar en el repo; NO publicar sin comprobar)

- Ti-6Al-4V: E = 114 GPa, ν = 0,34, σy ≈ 880 MPa (recocido),
  ρ = 4.430 kg/m³ → K ≈ 119 GPa, G ≈ 42 GPa.
- Al 6061-T6: E = 68,9 GPa, ν = 0,33, σy ≈ 276 MPa,
  ρ = 2.700 kg/m³ → K ≈ 68 GPa, G ≈ 26 GPa.
- Policarbonato: E = 2,3 GPa, ν = 0,37, σy ≈ 62 MPa,
  ρ = 1.200 kg/m³ → K ≈ 2,9 GPa, G ≈ 0,84 GPa.
  Advertencia: el policarbonato es un polímero; el modelo J2 de
  metal es una aproximación de primer orden. El constructor debe
  elegir y justificar en el README si usa J2 con límite bajo o
  hiperelasticidad neo-hookeana + J2 (tutorial
  `docs/source/learn/hyperelasticity/example.ipynb`).

### Qué se mide (una cifra por plano en el vídeo)

Por material, medido en el repo antes de verificar:

- Profundidad de la abolladura permanente tras la descarga (mm).
- Von Mises máximo durante la carga (MPa).
- Fuerza de reacción máxima del punzón (kN).
- Curva fuerza-desplazamiento (carga y descarga).

Orden cualitativo ESPERADO (verificar con las corridas, NO
imponerlo en los tests): titanio, la abolladura permanente más
somera, la fuerza y el von Mises más altos; aluminio, abolladura
profunda y fuerza intermedia; policarbonato, la mayor flexión bajo
carga, la fuerza más baja y la mayor recuperación elástica.

### Números del reel (contexto, NUNCA como medidos nuestros)

Máximos de escala ANSYS en pantalla, no mediciones
independientes: titanio 1.339,9 MPa sin perforar (el proyectil se
desintegra); aluminio 399,59 MPa, deformación plástica 2,4591,
proyectil incrustado; policarbonato 122,06 MPa, perforado. La
velocidad y el grosor del reel no son legibles: no citarlos.

## Entrega

- Vídeo: `penetracion-tres-materiales-9x16-v100.mp4`, **45,0 s
  exactos**, 1080×1920, 30 fps, h264, **con pista de audio real**
  (música propia CC0 1.0, sin voz genérica, sin narración).
- Español en pantalla, unidades SI (mm, MPa, kN),
  **una cifra por plano**. Coma decimal siempre.
- Sin leyenda de crédito al autor original en el vídeo.
- Toda función lleva comentario/docstring en español (qué hace,
  parámetros, qué devuelve, lo no obvio).
- Tests en verde (pytest del proyecto).
- Commit en `dev` + push a `origin/dev`. Informe con HEAD, tests,
  md5 del vídeo y números medidos.

## Esqueleto maestro (45 s, guía de marca §2.3)

Capas fijas: logo v2 (gráfico, no solo texto) en cabecera desde el
fotograma 0 junto a `REOX LAB`; pastilla «Modelado con JAX-FEM»
bajo la cabecera (y ≈ 130–200, NUNCA en la franja inferior);
simulación a cuadro completo 9:16; música propia CC0; zonas seguras
libres. Paleta: vino `#80001E`, dorado `#CCA757`, carbón `#131315`;
Montserrat.

1. **0–3 s — Gancho:** las tres placas lado a lado con el punzón
   YA bajando sobre la primera, con la pregunta en grande encima
   (1 línea): «¿El mismo punzón, tres placas?». Cero código.
2. **3–10 s — Referencia:** el montaje: mismo punzón de 9 mm,
   mismo grosor 6 mm, tres materiales (Ti, Al, policarbonato, con
   su E y su límite elástico). Una línea que declara la
   simplificación: «prueba lenta, no un disparo; el contacto es
   un desplazamiento impuesto».
3. **10–20 s — Cambio:** la penetración lenta, un material cada
   vez, misma escala, contador de profundidad en vivo (mm).
4. **20–24 s — Núcleo técnico:** sobre la simulación, fragmento
   FIJO de 1–6 líneas clave del código real, letra grande, sin
   recortar. Usar líneas reales del código (p. ej. el mapa de
   retorno J2 de `model.py` o el desplazamiento prescrito del
   perfil del punzón). El archivo completo queda en el repo y
   enlazado en la descripción.
5. **24–36 s — Contraste:** las tres abolladuras tras la descarga,
   lado a lado, misma escala: profundidad permanente por material
   y von Mises máximo.
6. **36–42 s — Veredicto:** se responde la pregunta inicial con
   los números MEDIDOS: la abolladura permanente, la fuerza máxima
   y el von Mises por material; por qué el titanio aguanta, el
   aluminio cede y el policarbonato se flexiona.
7. **42–45 s — Tarjeta final (3 s, diseño único):** fondo vino
   `#80001E`, «¡Suscríbete!» en dorado, lema «Ciencia y tecnología
   sin humo» en blanco, `@reoxlab` en dorado. Solo al final.

## Qué quitar respecto al original

- El impacto balístico (el nuestro es lento, con descarga).
- Los paneles y la marca de ANSYS (el nuestro es JAX-FEM).
- Cualquier cifra de velocidad, grosor o penetración del reel
  (no son legibles; las nuestras se miden en el repo).
- La perforación del policarbonato (en nuestro modelo no hay
  agujero; se dice en el vídeo).

## Render

- Estructura sugerida: clon de JAX-FEM en Magi
  (`/home/rixuko/jax-fem/`, usuario rixuko), env conda `jax-fem`,
  `JAX_PLATFORMS=cpu`. Proyecto nuevo en
  `/home/rixuko/penetracion-tres-materiales` (o app dentro del
  clon, según el coordinador de cola) basado en
  `applications/finite_plasticity/thin_plate.py` + `model.py`,
  con los parámetros K, G, H1, sig0 por material y el perfil del
  punzón como desplazamiento prescrito. Tres corridas separadas
  (una por material) como referencia. Render de los campos (von
  Mises, desplazamiento) a 1080×1920 con el render propio del
  proyecto (matplotlib/PIL); la simulación llena el cuadro 9:16.
  Música: sintetizar pista propia CC0 1.0 o reutilizar
  `soundtrack()` de `pong-ia/render.py`.
- Modelo de construcción: todo en Skynet. La corrida JAX-FEM corre en
  la máquina donde esté instalado JAX-FEM (hoy Magi, `/home/rixuko/jax-fem/`);
  el render y la verificación, en Skynet. El piloto a Magi para renders
  de Python se abandonó el 8 dic 2026.
- Añadir/actualizar tests: la corrida arranca y termina sin error
  en los tres materiales; números finitos y positivos;
  profundidad permanente ≥ 0 y ≤ profundidad máxima impuesta;
  curva fuerza-desplazamiento monótona en carga; duración 45,0 s;
  1080×1920; 30 fps; pista de audio presente; primer fotograma
  con el punzón bajando; tarjeta final solo en los últimos 3 s;
  sin texto «Inspirado en» en ningún fotograma. El orden
  cualitativo entre materiales se REPORTA, no se impone en tests.

## Verificación antes de entregar

- `ffprobe`: 1080×1920, 30 fps, 45,0 s, pista de audio presente.
- Fotogramas leídos: t≈0 (gancho, punzón bajando), t≈6
  (referencia, montaje + simplificación), t≈22 (núcleo técnico),
  t≈30 (contraste de las tres abolladuras), t≈39 (veredicto),
  t≈43,5 (tarjeta).
- `md5sum` del vídeo anotado en el informe.
- `git log --oneline -3` y `git status` limpio tras el push;
  HEAD = origin/dev.
- Crons (SOLO tras verificar, los crea el agente principal):
  IG/Threads el 1 abr 19:00; FB/YT programar el 4 mar 19:00;
  X programar el 4 mar 19:15.

## Dudas abiertas para el build

1. Perfil de la punta del punzón: ojiva exacta del proyectil 9 mm
   o casquete esférico. Fijar la función en el repo.
2. Modelo del policarbonato: J2 con límite bajo o neo-hookeano +
   J2. Elegir y justificar en el README; declarar la
   aproximación en el vídeo.
3. Malla graduada hacia el centro: `thin_plate.py` usa
   `box_mesh_gmsh` uniforme; verificar si un refinamiento local
   es viable en esta versión de JAX-FEM o se queda uniforme.
4. Profundidad máxima (3 mm de referencia) y número de pasos:
   ajustar para que el Newton converja (line search obligatorio;
   el aluminio del reel llega a deformación plástica 2,4591 y
   puede atascar el retorno J2).
5. Extracción de la fuerza de reacción: confirmar cómo se obtiene
   la fuerza total sobre los nodos con desplazamiento prescrito
   (suma de fuerzas nodales o a partir del campo de tensiones) y
   documentarlo; si JAX-FEM no la da directa, calcularla y
   validarla contra la curva de `thin_plate.py`.
6. Tres corridas separadas (recomendado) o una corrida
   parametrizada: decidir en el repo.
