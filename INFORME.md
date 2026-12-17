# Verificación · Reox Lab v1.0.0

Se verificó en Magi el HEAD de entrega `43ad2b4c46c2b6c2a7b90f3bfbbf96613558aa48` de dev. El commit siguiente incorpora únicamente este informe. Se obtiene el HEAD del informe con `git rev-parse HEAD`. Se ejecutó `python3 -m pytest -q` con 6 passed. Graphify extrajo 56 nodos y 79 aristas.

## Vídeo y audio

Se obtuvo el MD5 `11ac4bbf7c6bdf962ac60557d9ac56db` del MP4. Se comprobó con ffprobe el siguiente contenido.

```text
stream|codec_name=h264|width=1080|height=1920|r_frame_rate=30/1|duration=45.000000|nb_frames=1350
stream|codec_name=aac|sample_rate=48000|r_frame_rate=0/0|duration=45.000000|nb_frames=2111
format|duration=45.000000
```

El residuo módulo tres del MD5 del nombre del proyecto es 2. Se usó pulso, música propia CC0 1.0. FFmpeg volumedetect midió −15,9 dB de media y −1,0 dB de máximo en el audio decodificado.

Se extrajeron y revisaron los PNG en frames/ a 0, 6, 22, 30, 39 y 43,5 s. Se comprobaron el logo y los punzones, la declaración de prueba lenta, el código completo del casquete mostrado en pantalla, las tres huellas, la fuerza del aluminio y la tarjeta vino. Se contrastaron los dos primeros cuadros del render para comprobar el movimiento. La portada corresponde a 30 s.

## Mediciones y alcance

La Tabla 1 registra las cifras rotuladas por material. Se impuso una profundidad central de hasta 3,00 mm en placas de 6 mm con punzón de 9 mm de diámetro y radio de curvatura de 18 mm.

**Tabla 1. Entradas elásticas y mediciones de carga y descarga**

| Material | E (GPa) | Fluencia (MPa) | Huella (mm) | Von Mises (MPa) | Fuerza (kN) |
|---|---:|---:|---:|---:|---:|
| Titanio | 114,0 | 880 | 1,34 | 1145,5 | 86,03 |
| Aluminio | 68,9 | 276 | 1,83 | 463,0 | 34,53 |
| Policarbonato | 2,3 | 62 | 0,33 | 66,7 | 2,85 |

En la Tabla 1 se observa que el policarbonato recuperó más desplazamiento que el titanio. El aluminio conservó la huella más profunda. Se verificaron el balance de reacciones y la monotonía de la carga. La validación experimental y el estudio de convergencia espacial quedan pendientes.

## Ajustes al SPEC

Se usaron 484 HEX8 por cuadrante con refinamiento central para reducir el costo en CPU. Se mantuvieron los diez incrementos y las cinco descargas. La primera prueba en precisión simple se detuvo por estancamiento del residuo. Se repitió el cálculo en doble precisión con ensamblaje de JAX-FEM y Newton con búsqueda lineal en los grados libres. La reacción se obtuvo directamente del residuo y se contrastó con los apoyos. No se necesitó estimarla a partir de tensiones.

Se retiraron fuerzas nodales para liberar la superficie. Se utilizó un endurecimiento supuesto y se aproximó el polímero con J2. Se detallan en README las referencias y las restricciones del desplazamiento impuesto. El ensayo no resuelve impacto, contacto unilateral ni perforación.

Para mantener una cifra por plano se repartieron las dimensiones y propiedades entre referencia y carga. Las huellas y tensiones se rotularon durante el contraste y las fuerzas durante el veredicto. Se apilaron los cortes a igual escala para facilitar su lectura en vertical. La descripción incluye la ruta local del código, ya que no se creó un repositorio público. Por instrucción expresa se omitieron push y programación. Los textos quedan para revisión de Francisco.
