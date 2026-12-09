# Juego de estructuras anatómicas

Juego de estudio hecho con las imágenes del 3.er parcial (fotos del atlas de Rohen con rótulos escritos a mano). Los nombres escritos a mano quedan tapados con recuadros.

Para jugar, abre `index.html` en el navegador. Necesita que `data.js` y la carpeta `img/` estén junto a él.

## Modos

- **Te señalo**: un rótulo se marca en azul y tú eliges su nombre entre cuatro opciones, o lo escribes. No importan los acentos ni las mayúsculas, y puedes omitir "Músculo", "Arteria", etc.
- **Tú señalas**: el juego te da un nombre y tú tocas el recuadro correcto. Tienes dos intentos.
- **Explorar**: tocas un recuadro (o un nombre de la lista) para destaparlo.

Puedes jugar con una imagen, con una sección o con todas mezcladas. Al terminar una ronda puedes repasar solo los fallos.

## Imágenes incluidas

13 imágenes y 250 rótulos: 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 14, 16 y 17 del PDF. No se incluyen la 6, la 7 y la 13 porque no tienen nombres escritos, ni la 15, que es la misma foto que la 14.

## Fuente

En el PDF, la letra a mano son trazos vectoriales, así que se leen directamente del archivo:

1. `fuente/detect.py PDF trabajo`: separa las líneas guía de la letra y renderiza cada página.
2. `fuente/lineas.py trabajo`: agrupa la letra en renglones (recuadros girados) y genera imágenes numeradas para transcribir.
3. `fuente/rotulos/pNN.txt`: el nombre de cada rótulo, ligado a los números de esos renglones.
4. `fuente/build.py PDF trabajo fuente/rotulos salida`: genera `data.js` y las imágenes recortadas, y borra la letra que no es rótulo (firmas) fuera de las fotos.

Necesita Python 3 con `pymupdf`, `opencv-python-headless`, `numpy` y `Pillow`.
