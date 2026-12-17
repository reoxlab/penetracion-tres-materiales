# Penetración en tres materiales · Reox Lab v1.0.0

Se impuso una penetración central de 3 mm en una placa de 100 × 100 × 6 mm. Se fijaron las cuatro caras laterales y se retiró la fuerza hasta dejar libre la cara superior. Se trata de una prueba lenta, no un disparo. La profundidad residual se midió en el centro respecto al plano inicial de la cara superior. El tiempo del vídeo corresponde al montaje.

La Tabla 1 reúne las mediciones de las tres corridas. Se tomó el máximo de von Mises entre todos los puntos de integración y los diez estados de carga. La fuerza se obtuvo antes de eliminar los grados de libertad prescritos.

**Tabla 1. Resultados de la simulación en la malla reducida**

| Material | Huella (mm) | Fuerza máxima (kN) | Von Mises máximo (MPa) |
|---|---:|---:|---:|
| Ti-6Al-4V | 1,34 | 86,03 | 1145,5 |
| Al 6061-T6 | 1,83 | 34,53 | 463,0 |
| Policarbonato | 0,33 | 2,85 | 66,7 |

En la Tabla 1 se observa que el titanio requirió la mayor fuerza, mientras que el policarbonato dejó la huella más somera. Se impuso la misma profundidad central en los tres casos. Por lo tanto, no se puede atribuir al polímero una mayor penetración bajo carga. Su cociente entre el límite elástico y el módulo de Young es mayor, lo que permite una mayor deformación elástica uniaxial antes de la fluencia.

## Modelo y parámetros

Se utilizó la clase Plasticity de JAX-FEM en deformaciones finitas, con criterio de fluencia J2 basado en el segundo invariante del esfuerzo desviador. Se adaptó en memoria el método get_maps del clon indicado abajo para sustituir sus cuatro constantes. Se mantuvo el retorno plástico original. Se eligió el mismo modelo para aislar la influencia de los parámetros. Para el policarbonato se omiten la sensibilidad a la presión, la dependencia de la rapidez y la viscoelasticidad. Se excluyen la fractura y la perforación en todos los materiales.

La Tabla 2 indica los parámetros empleados. Se usó elasticidad isótropa y se calculó el módulo volumétrico como K = E/[3(1 − 2ν)] y el de corte como G = E/[2(1 + ν)], donde E es el módulo de Young y ν el coeficiente de Poisson. Se eligió un endurecimiento isótropo lineal H = 0,01 E, donde H es la pendiente respecto a la deformación plástica equivalente. Se trata de una hipótesis común de endurecimiento débil, pendiente de calibración.

**Tabla 2. Datos nominales de entrada**

| Material | E (GPa) | ν | Fluencia (MPa) | H (MPa) |
|---|---:|---:|---:|---:|
| Ti-6Al-4V recocido | 114 | 0,34 | 880 | 1140 |
| Al 6061-T6 | 68,9 | 0,33 | 276 | 689 |
| Policarbonato | 2,3 | 0,37 | 62 | 23 |

En la Tabla 2 se redondearon los valores del titanio de 113,8 GPa y 0,342 documentados en [Crystals, Tabla 1](https://www.mdpi.com/2073-4352/14/1/20). Para el aluminio se consultó [ASM MatWeb](https://asm.matweb.com/search/SpecificMaterial.asp?bassnum=MA6061T6). Para el polímero se combinaron el módulo de tracción de [SABIC, manual LEXAN THERMOCLEAR, p. 11](https://ff.sabic.eu/uploads/resources/LEXAN%E2%84%A2%20THERMOCLEAR%E2%84%A2%20Sheet%20Technical%20Manual%202023%20%20English.pdf#page=11) y los valores de fluencia y Poisson de [SABIC, LEXAN 8010](https://polymerfilms.com/wp-content/uploads/2023/06/Polymerfilms-SABIC-lexan-8010sg-uncoated-film-datasheet.pdf). Son valores representativos de productos distintos. Queda pendiente caracterizar una placa específica. La densidad no interviene en el equilibrio cuasiestático.

## Discretización y comprobaciones

Se resolvió un cuadrante con simetría normal en ambos planos de corte. Se emplearon 11 × 11 × 4 hexaedros trilineales de ocho nodos (HEX8) y ocho puntos de Gauss por celda. El espaciado central es de 1,5 mm. Los 484 elementos equivalen por reflexión a 1936 en la placa completa. Se usó Newton en doble precisión con búsqueda lineal por reducción sucesiva del paso y solución directa dispersa de SciPy.

La altura se definió por h(r) = R − √(R² − r²), donde R es el radio de curvatura de 18 mm y r la distancia radial inicial en mm. Se prescribió u_z = −máx(0, δ − h) en el disco de radio 4,5 mm, donde u_z es el desplazamiento vertical y δ la penetración central. El incremento fue de 0,3 mm. Los nodos del disco aún no alcanzados se mantuvieron a altura inicial. Pueden aparecer tracciones locales porque no se resolvió contacto unilateral.

Se sumaron las componentes verticales del residuo interno en el disco, se invirtió el signo y se multiplicó por cuatro para reconstruir la fuerza sobre la placa completa. Las contribuciones nodales ya incorporan el volumen del cuadrante. Se liberó el disco y se redujeron las fuerzas nodales del último paso en cinco fracciones iguales. Así se evita imponer una huella nula al finalizar. Se verificó el balance con los empotramientos, con discrepancia inferior a 0,000002 N y norma residual libre inferior a 0,000005 N. Quedan pendientes la convergencia de malla y la validación experimental.

## Reproducción en Magi

Se usó el clon local de JAX-FEM en la revisión 01d11bdb57aa76dcfe7189e0e77d067960c2a6ac. El cálculo depende de la estructura de get_maps de esa revisión. Se requiere el entorno conda indicado en scripts/correr.sh. Para el vídeo se usaron Python del sistema, NumPy, Pillow, Montserrat variable y FFmpeg. La pista local es ~/musica-reoxlab/reoxlab-tema-pulso-45s-norm.wav.

```bash
bash scripts/correr.sh
python3 scripts/video.py
python3 -m pytest -q
```

En [el cálculo](scripts/calcular.py) se guardan los estados inicial, de carga y de descarga. Los archivos NPZ contienen las coordenadas x y z, desplazamientos u en mm y el máximo de von Mises por celda en MPa. Las [curvas](resultados/medidas.json) contienen pares de profundidad central y fuerza. El render interpola los estados y refleja el cuadrante. Los colores representan tensión con escala común de raíz cuadrada, del azul a 0 MPa al rojo oscuro a 1145,5 MPa. La línea discontinua marca la superficie inicial. Las barras se normalizan al máximo de cada magnitud. Durante el contraste se muestra el campo residual y se rotulan por separado los máximos de carga.

El material de publicación queda sujeto a revisión de Francisco.
