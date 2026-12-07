# Plantilla reutilizable de canal

Esta carpeta contiene una plantilla para crear otro canal sin reconstruir el sistema.

## Cómo usarla

1. Crea un repositorio nuevo a partir de una copia de este proyecto (o copia esta carpeta al repositorio del nuevo canal).
2. Copia `templates/channel/.github/workflows/shorts.yml` a `.github/workflows/shorts.yml` en la raíz del nuevo repositorio.
3. En **Settings → Secrets and variables → Actions → Secrets**, crea:
   - `GEMINI_API_KEY`: clave de Gemini.
   - `YOUTUBE_TOKEN_JSON`: contenido completo del token OAuth de ESE canal, en JSON.
4. En **Settings → Secrets and variables → Actions → Variables**, configura:
   - `CHANNEL_NAME`: nombre del canal.
   - `CHANNEL_NICHE`: temática concreta (por ejemplo, historias de dilemas cotidianos).
   - `LANGUAGE`: idioma, por ejemplo `es` o `en`.
   - `SCRIPT_STYLE`: formato compatible, por ejemplo `reddit`, `facts` o `story`.
   - `TTS_VOICE`: voz Edge TTS adecuada al idioma, por ejemplo `es-ES-AlvaroNeural`.
   - `VIDEO_DURATION`: duración objetivo en segundos, por ejemplo `42`.
   - `GAMEPLAY_DRIVE_ID`: ID de un vídeo de fondo que tengas derecho a reutilizar, alojado en Google Drive y accesible mediante enlace.
   - `YT_PRIVACY`: empieza con `private`. Cambia a `public` solo después de validar la calidad y los permisos.
5. Ejecuta **Actions → Generate channel Short → Run workflow**.

## Importante

- Cada canal debe tener su propio `YOUTUBE_TOKEN_JSON`; no reutilices el token de otro canal.
- No guardes claves ni tokens en archivos del repositorio.
- El workflow de esta carpeta es una plantilla: no se ejecuta desde aquí. Debe copiarse a `.github/workflows/` en el repositorio de cada canal.
- El calendario de ejemplo ejecuta dos veces al día en UTC. GitHub Actions puede retrasar los horarios y sus minutos gratuitos son limitados; no es una garantía de publicación exacta ni de funcionamiento ilimitado.
- El ejemplo mantiene la privacidad en `private` si no configuras la variable. Para publicar automáticamente, establece `YT_PRIVACY=public` cuando el canal esté listo.
- Usa gameplay, música, imágenes e historias con derechos o permisos adecuados. No des por hecho que un vídeo etiquetado como “free to use” permite cualquier reutilización o monetización.
- Las historias deben ser originales o transformadas con aportación creativa suficiente. La automatización por sí sola no garantiza monetización ni alcance.

