# Predictor de Metaboloma Intestinal desde Metagenoma (Dual-Head VAE)

Aplicación web y modelo de aprendizaje profundo basado en un **Dual-Head Variational Autoencoder (VAE)** para predecir el perfil metabólico fecal (**466 metabolitos identificados**) a partir de abundancias relativas de géneros bacterianos del microbioma intestinal (**157 géneros centrales**), en el contexto de Enfermedad Inflamatoria Intestinal (**IBD**: *Crohn's Disease* [CD], *Ulcerative Colitis* [UC] y controles sanos).

[[https://static.streamlit.io/badges/streamlit_badge_black_white.svg]](https://vae-metaboloma-kjiftpeuexqsc5xwxrfvym.streamlit.app/)

Aplicación web y modelo de aprendizaje profundo basado en un **Dual-Head Variational Autoencoder (VAE)** para predecir el perfil metabólico fecal (**466 metabolitos identificados**) a partir de abundancias relativas de géneros bacterianos del microbioma intestinal (**157 géneros centrales**), en el contexto de Enfermedad Inflamatoria Intestinal (**IBD**: *Crohn's Disease* [CD], *Ulcerative Colitis* [UC] y controles sanos).

**Demo en vivo:** [Abrir la aplicación web](https://vae-metaboloma-kjiftpeuexqsc5xwxrfvym.streamlit.app/)

---

## Arquitectura del Modelo

![Arquitectura_VAE](Arquitectura_VAE.jpeg)

En lugar de un VAE estándar que solo reconstruye su entrada, este proyecto implementa un **Dual-Head VAE**:
- **Preprocesamiento:** Transformación *Centered Log-Ratio* (**CLR**) + `StandardScaler` sobre 157 géneros filtrados ($\text{prevalencia} \ge 20\%$, $\text{abundancia media} \ge 5 \times 10^{-4}$), y transformación `log1p` + `StandardScaler` sobre los 466 metabolitos anotados.
- **Encoder:** Comprime los 157 géneros a un espacio latente probabilístico de **24 dimensiones** ($\mu, \log \sigma^2$) usando `Linear(157, 96) -> LayerNorm -> GELU -> Dropout(0.4)`.
- **Decoder Y (cabeza principal):** Predice las intensidades de los **466 metabolitos** desde $z$.
- **Decoder X (cabeza auxiliar):** Reconstruye los **157 géneros** desde $z$ como regularizador composicional multitarea.
- **Función de pérdida:**
  $$\mathcal{L} = \text{MSE}(Y, \hat{Y}) + 0.3 \cdot \text{MSE}(X, \hat{X}) + \beta \cdot D_{\text{KL}}(q(z\vert{}X) \parallel \mathcal{N}(0, I))$$

---

## Resultados Principales

Evaluado mediante validación cruzada estratificada (**5-Fold `StratifiedKFold`** sobre 220 pacientes únicos: `88 CD`, `76 UC`, `56 Control`) sin *data leakage*:

| Modelo | Mediana Spearman | Mediana $R^2$ | Metabolitos $\rho > 0.30$ | Metabolitos $\rho > 0.40$ |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline Ridge** ($\alpha = 100$) | `0.394` | `0.136` | `317 / 466` | `229 / 466` |
| **Dual-Head VAE** | **`0.405`** | **`0.164`** | **`334 / 466`** | **`236 / 466`** |

- El **Dual-Head VAE** supera al baseline lineal en **267 de 466 metabolitos (`57.3%`)**.
- **Biomarcadores mejor predichos:** `urobilin` ($\rho = 0.861$, $R^2 = 0.751$), `sebacate` ($\rho = 0.786$), `chenodeoxycholate` ($\rho = 0.775$), `eicosatrienoic acid` ($\rho = 0.760$), `C14 carnitine` ($\rho = 0.749$) y `cholate` ($\rho = 0.747$).
- **Espacio latente:** Sin usar etiquetas clínicas durante el entrenamiento, la proyección PCA de $z$ captura el `54.1%` de la varianza en 2D y reproduce el gradiente clínico **`Control <-> UC <-> CD`**.
- **Validación externa por cohorte** (entrenando solo en PRISM $n=155$ y evaluando en LifeLines DEEP + NLIBD $n=65$): mantiene una correlación mediana de Spearman de `0.287` (`229 / 466` metabolitos con $\rho > 0.30$).

---

## Estructura del Repositorio

```text
├── streamlit_app.py               # Interfaz web interactiva (Streamlit) y pipeline de inferencia
├── requirements.txt               # Dependencias de Python
├── Arquitectura_VAE.jpeg          # Diagrama de arquitectura del modelo
└── artifacts/
    ├── dual_head_vae.pt           # Pesos entrenados del Dual-Head VAE (220 pacientes)
    ├── preprocessors.joblib       # Lista exacta de 157 géneros, 466 metabolitos y escaladores
    └── latent_ref.joblib          # Referencia PCA 2D del espacio latente (Control / UC / CD)
