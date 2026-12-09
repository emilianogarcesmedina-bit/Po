# Juego de estructuras anatómicas

Juego de estudio hecho con las láminas del PDF de rótulos (atlas de Rohen). Los nombres escritos a mano quedan tapados con recuadros.

Para jugar, abre `index.html` en el navegador. Necesita que `data.js` y la carpeta `img/` estén junto a él.

## Modos

- **Te señalo**: un rótulo se marca en azul y tú eliges su nombre entre cuatro opciones, o lo escribes. No importan los acentos ni las mayúsculas, y puedes omitir "Músculo", "Arteria", etc.
- **Tú señalas**: el juego te da un nombre y tú tocas el recuadro correcto. Tienes dos intentos.
- **Explorar**: tocas un recuadro (o un nombre de la lista) para destaparlo.

Puedes jugar con una lámina, con una sección o con todas mezcladas. Al terminar una ronda puedes repasar solo los fallos.

## Fuente

- `fuente/rotulos/pNN.txt`: los nombres transcritos de cada lámina, ligados a los recuadros que detectó `fuente/detect.py`.
- `fuente/build.py`: genera `data.js` y las imágenes recortadas a partir de esos archivos.

La lámina 17 no está incluida porque no tiene nombres escritos.
