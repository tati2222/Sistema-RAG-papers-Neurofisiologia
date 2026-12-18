# Sistema RAG para estudio de Neurofisiología

Notebook de Google Colab que arma un asistente de estudio (RAG — Retrieval-Augmented Generation)
para la materia **Neurofisiología**: responde preguntas basándose únicamente en los manuales,
papers y clases ya indexados, citando libro y página.

No depende de Claude.ai ni de ningún plan pago: corre con tu propia cuenta de Google (Colab + Drive)
y usa la capa gratuita de la **API de Gemini**. No hay un límite artificial de preguntas, más allá de
la cuota gratuita diaria de Gemini (muy generosa para uso personal/académico).

## Cómo funciona

1. **Búsqueda (sin IA, sin límite):** un buscador TF-IDF, implementado en Python puro, encuentra los
   fragmentos de texto más relevantes para la pregunta dentro del material indexado.
2. **Respuesta (Gemini):** esos fragmentos se le pasan a Gemini junto con la pregunta, con la
   instrucción de responder *solo* con esa información y citar libro/paper + página. Si la respuesta
   no está en el material, Gemini lo dice en vez de inventar.

## ⚠️ Los documentos no están en este repo

Por motivos de copyright, el texto de los manuales y papers (`rag_data/`, el `.zip` con el índice)
**no se sube a GitHub**. Vive únicamente en una carpeta privada de tu Google Drive. Este repo solo
tiene el código.

## Cómo usarlo

1. Abrí [`colab_neurofisiologia_rag.ipynb`](colab_neurofisiologia_rag.ipynb) en Google Colab
   (botón "Open in Colab" o `File > Open notebook > GitHub` pegando la URL de este repo).
2. En tu Google Drive, creá una carpeta `Neurofisiologia_RAG` y subí ahí tu `neurofisio_rag_data.zip`
   (el índice de tus propios materiales).
3. Conseguí una clave gratuita en [Google AI Studio](https://aistudio.google.com/apikey) (con tu
   cuenta de Google, sin tarjeta).
4. En Colab: ícono de llave 🔑 en la barra lateral → *Add new secret* → nombre `GEMINI_API_KEY`,
   pegá tu clave, activá *Notebook access*.
5. `Runtime > Run all`.

## Estructura

- `colab_neurofisiologia_rag.ipynb` — el notebook completo (montaje de Drive, índice de búsqueda,
  conexión con Gemini, chat interactivo).
- `requirements.txt` — dependencia de Python usada (`google-genai`); Colab ya trae el resto.
