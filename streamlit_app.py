import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="IBD Dual-Head VAE", layout="wide")

class DualHeadVAE(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=96, latent_dim=24, dropout=0.4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)
        self.decoder_y = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, out_dim)
        )
        self.decoder_x = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, in_dim)
        )

    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def forward(self, x):
        mu, logvar = self.encode(x)
        return self.decoder_y(mu), self.decoder_x(mu), mu, logvar

def clr_transform(X, eps=1e-6):
    X_eps = np.log(X + eps)
    return X_eps - X_eps.mean(axis=1, keepdims=True)

@st.cache_resource
def cargar_modelo():
    device = torch.device("cpu")
    prep = joblib.load("artifacts/preprocessors.joblib")
    ref = joblib.load("artifacts/latent_ref.joblib")
    m = DualHeadVAE(in_dim=len(prep["selected_genera"]), out_dim=len(prep["mtb_cols"])).to(device)
    m.load_state_dict(torch.load("artifacts/dual_head_vae.pt", map_location=device))
    m.eval()
    return m, prep, ref, device

model, prep, ref, device = cargar_modelo()
sel_cols, out_cols = prep["selected_genera"], prep["mtb_cols"]

st.title("Predictor de Metaboloma Intestinal desde Metagenoma (Dual-Head VAE)")
st.write("Sube una tabla de abundancias relativas por género (`.tsv` o `.csv`) para predecir **466 metabolitos anotados** y ubicar las muestras en el espectro **Control / UC / CD**.")

archivo = st.file_uploader("Sube tu tabla de géneros", type=["tsv", "csv"])

if archivo is not None:
    sep = "\t" if archivo.name.endswith(".tsv") else ","
    df = pd.read_csv(archivo, sep=sep)
    samples = df["Sample"].values if "Sample" in df.columns else [f"Muestra_{i+1}" for i in range(len(df))]

    encontrados = len(set(df.columns).intersection(set(sel_cols)))
    st.info(f"**Muestras procesadas:** {len(df)}  |  **Géneros coincidentes con el modelo:** {encontrados} / {len(sel_cols)} ({encontrados / len(sel_cols):.1%})")

    X_aligned = df.reindex(columns=sel_cols, fill_value=0.0).values.astype(float)
    X_proc = prep["sx"].transform(clr_transform(X_aligned))

    with torch.no_grad():
        y_s, _, mu_new, _ = model(torch.tensor(X_proc, dtype=torch.float32, device=device))

    y_log = prep["sy"].inverse_transform(y_s.cpu().numpy())
    y_orig = np.clip(np.expm1(y_log), a_min=0.0, a_max=None)

    df_out = pd.DataFrame(y_orig, columns=out_cols)
    df_out.insert(0, "Sample", samples)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"Control": "#16a34a", "UC": "#f59e0b", "CD": "#dc2626"}
    for grp in ["Control", "UC", "CD"]:
        idx = (ref["groups"] == grp)
        axes[0].scatter(ref["Z_2d"][idx, 0], ref["Z_2d"][idx, 1], label=f"Ref: {grp}", alpha=0.35, s=30, color=colors[grp])

    z_new_2d = ref["pca"].transform(mu_new.cpu().numpy())
    axes[0].scatter(z_new_2d[:, 0], z_new_2d[:, 1], label="Tus muestras", color="#1d4ed8", edgecolor="black", marker="*", s=180, zorder=5)
    axes[0].set_title("Ubicación en el Espacio Latente del VAE")
    axes[0].set_xlabel("PC1"); axes[0].set_ylabel("PC2")
    axes[0].legend(); axes[0].grid(alpha=0.25)

    claves = ["urobilin", "sebacate", "chenodeoxycholate", "cholate", "eicosatrienoic acid", "carnitine"]
    cols_clave = [next((c for c in out_cols if kw in c.lower()), None) for kw in claves]
    cols_clave = [c for c in cols_clave if c is not None]
    if cols_clave:
        vals_mean = np.log1p(df_out[cols_clave]).mean(axis=0)
        etiquetas = [c.split(": ")[-1] for c in cols_clave]
        axes[1].barh(etiquetas, vals_mean.values, color="#2563eb", alpha=0.85)
        axes[1].set_xlabel("Abundancia predicha promedio (log1p)")
        axes[1].set_title("Perfil de metabolitos clave predichos")
        axes[1].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig)

    st.subheader("Vista previa del perfil metabólico (primeras 10 columnas)")
    st.dataframe(df_out.iloc[:, :10])

    st.download_button(
        label="Descargar tabla completa (466 metabolitos .tsv)",
        data=df_out.to_csv(sep="\t", index=False).encode("utf-8"),
        file_name="perfil_metabolico_predicho.tsv",
        mime="text/tab-separated-values"
    )
