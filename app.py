import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import torch

from eksperimen_hea_hybrid_ai import (
    ELEMENTS,
    compute_thermodynamic_descriptors,
    load_or_generate_empirical_dataset,
    train_gan,
    train_pinn,
    predict_with_pinn,
    run_nsga2_optimization,
)

st.set_page_config(page_title="Hybrid AI HEA Optimizer (Fe-Cr-Ni-Mo-Al)", layout="wide")

st.title("🔬 Sistem Optimasi Paduan Entropi Tinggi Kuiner (Fe-Cr-Ni-Mo-Al)")
st.markdown("**Arsitektur Hybrid AI (GAN – PINN – NSGA-II) dengan Audit Anti-Halusinasi SHAP GradientExplainer**")

@st.cache_resource
def initialize_models():
    df_emp = load_or_generate_empirical_dataset(n_samples=340)
    df_syn, _, _ = train_gan(df_emp, epochs=300, n_synthetic=1000)
    df_aug = pd.concat([df_emp, df_syn], ignore_index=True)
    pinn_model, sc_x, sc_y = train_pinn(df_aug, epochs=400)
    return df_emp, df_aug, pinn_model, sc_x, sc_y

with st.spinner("Melatih Surrogate Model PINN & Memvalidasi Hukum Termodinamika..."):
    df_emp, df_aug, pinn_model, sc_x, sc_y = initialize_models()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Eksplorasi Dataset & Termodinamika",
    "2. Simulasi Prediksi Properti (PINN)",
    "3. Optimasi Multi-Objektif (NSGA-II)",
    "4. Audit Anti-Halusinasi (SHAP)"
])

with tab1:
    st.subheader("Distribusi Dataset Empiris (N = 340) & Parameter Termodinamika")
    st.dataframe(df_emp.head(15), use_container_width=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.scatterplot(data=df_emp, x="VEC", y="delta", hue="Phase", ax=ax)
    ax.axhline(6.6, color="red", linestyle="--", label="Batas δ = 6.6%")
    ax.legend()
    st.pyplot(fig)

with tab2:
    st.subheader("Simulasi Komposisi Non-Ekuiatomik Fe-Cr-Ni-Mo-Al")
    cols = st.columns(5)
    c_fe = cols[0].slider("Fe (at.%)", 5.0, 50.0, 34.0)
    c_cr = cols[1].slider("Cr (at.%)", 5.0, 40.0, 24.0)
    c_ni = cols[2].slider("Ni (at.%)", 5.0, 45.0, 26.0)
    c_mo = cols[3].slider("Mo (at.%)", 0.5, 25.0, 2.5)
    c_al = cols[4].slider("Al (at.%)", 1.0, 25.0, 13.5)

    comp_arr = np.array([[c_fe, c_cr, c_ni, c_mo, c_al]])
    comp_norm = comp_arr / np.sum(comp_arr)
    preds, thermo, _ = predict_with_pinn(pinn_model, sc_x, sc_y, comp_norm)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hardness (HV)", f"{preds[0, 0]:.1f} HV")
    c2.metric("Yield Strength", f"{preds[0, 1]:.1f} MPa")
    c3.metric("Oxidation Mass Gain", f"{preds[0, 2]:.3f} mg/cm²")
    c4.metric("Prediksi Fasa Kristal", thermo["Phase"].iloc[0])

    st.write("**Hasil Audit 5 Parameter Termodinamika:**")
    st.dataframe(thermo, use_container_width=True)

with tab3:
    st.subheader("Pencarian Kandidat Pareto Front Optimal (Minimasi Mo)")
    n_gen = st.slider("Jumlah Generasi NSGA-II", 20, 150, 60)
    if st.button("Jalankan Optimasi Multi-Objektif"):
        pareto_df, g_t, r_t = run_nsga2_optimization(pinn_model, sc_x, sc_y, pop_size=120, generations=n_gen)
        st.success(f"Optimasi selesai dalam {r_t:.2f} detik ({g_t:.4f} detik/generasi). Ditemukan {len(pareto_df)} solusi valid.")
        st.dataframe(pareto_df.sort_values("Mo").head(10), use_container_width=True)

with tab4:
    st.subheader("Interpretabilitas & Verifikasi Anti-Halusinasi SHAP GradientExplainer")
    feature_cols = ELEMENTS + ["VEC", "delta", "Delta_Hmix", "Delta_Smix", "Omega"]
    x_bg = torch.tensor(sc_x.transform(df_aug[feature_cols].sample(80, random_state=42).values), dtype=torch.float32)
    x_sample = torch.tensor(sc_x.transform(df_emp[feature_cols].head(50).values), dtype=torch.float32)

    explainer = shap.GradientExplainer(pinn_model, x_bg)
    shap_vals = explainer.shap_values(x_sample)
    shap_ys = shap_vals[1] if isinstance(shap_vals, list) else shap_vals[:, :, 1]

    fig_shap, ax_shap = plt.subplots(figsize=(9, 5))
    shap.summary_plot(shap_ys, df_emp[feature_cols].head(50), feature_names=feature_cols, show=False)
    st.pyplot(fig_shap)
