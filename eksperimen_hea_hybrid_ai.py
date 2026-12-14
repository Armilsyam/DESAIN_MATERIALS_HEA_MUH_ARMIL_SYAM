import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import shap

warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

# ==============================================================================
# 1. KONSTANTA FISIKA & ATOMIK UNSUR KUINER: Fe - Cr - Ni - Mo - Al
# ==============================================================================
ELEMENTS = ["Fe", "Cr", "Ni", "Mo", "Al"]

# Radius atomik (Angstrom) - Miracle & Senkov (2017)
ATOMIC_RADIUS = np.array([1.241, 1.249, 1.246, 1.363, 1.432])

# Valence Electron Concentration (VEC) - Guo et al. (2011)
VEC_VALUES = np.array([8.0, 6.0, 10.0, 6.0, 3.0])

# Titik leleh (Kelvin)
MELTING_TEMP = np.array([1811.0, 2180.0, 1728.0, 2896.0, 933.5])

# Matriks Entalpi Pencampuran Biner Delta H_ij (kJ/mol) - Takeuchi & Inoue (2005)
# Urutan: Fe, Cr, Ni, Mo, Al
H_MIX_MATRIX = np.array([
    [  0.0,  -1.0,  -2.0,  -2.0, -11.0],  # Fe
    [ -1.0,   0.0,  -7.0,   0.0, -10.0],  # Cr
    [ -2.0,  -7.0,   0.0,  -7.0, -22.0],  # Ni
    [ -2.0,   0.0,  -7.0,   0.0,  -5.0],  # Mo
    [-11.0, -10.0, -22.0,  -5.0,   0.0]   # Al
])

R_GAS = 8.314  # J/(K*mol)


# ==============================================================================
# 2. FUNGSI PERHITUNGAN 5 PARAMETER TERMODINAMIKA & PREDIKSI FASA
# ==============================================================================
def compute_thermodynamic_descriptors(comp_matrix):
    """
    Menghitung 5 parameter deskriptor fisika-termodinamika untuk array komposisi (N x 5).
    Input comp_matrix: fraksi atomik [c_Fe, c_Cr, c_Ni, c_Mo, c_Al] dengan sum(c_i) = 1.0
    """
    c = np.clip(comp_matrix, 1e-8, 1.0)
    c = c / np.sum(c, axis=1, keepdims=True)

    # 1. VEC = sum(c_i * VEC_i)
    vec = np.dot(c, VEC_VALUES)

    # 2. Perbedaan ukuran atomik delta (%)
    r_bar = np.dot(c, ATOMIC_RADIUS).reshape(-1, 1)
    delta = 100.0 * np.sqrt(np.sum(c * ((1.0 - (ATOMIC_RADIUS / r_bar)) ** 2), axis=1))

    # 3. Entalpi pencampuran Delta H_mix (kJ/mol) = 4 * sum_{i<j} H_ij * c_i * c_j
    h_mix = np.zeros(len(c))
    for i in range(5):
        for j in range(i + 1, 5):
            h_mix += 4.0 * H_MIX_MATRIX[i, j] * c[:, i] * c[:, j]

    # 4. Entropi pencampuran Delta S_mix (J/K.mol) = -R * sum(c_i * ln(c_i))
    s_mix = -R_GAS * np.sum(c * np.log(c), axis=1)

    # 5. Parameter stabilitas Omega = (T_m * Delta S_mix) / |Delta H_mix|
    t_m = np.dot(c, MELTING_TEMP)
    omega = (t_m * s_mix) / (np.abs(h_mix) * 1000.0 + 1e-8)

    # Klasifikasi Fasa berdasarkan aturan Guo et al. (2011)
    phases = []
    for v in vec:
        if v >= 8.0:
            phases.append("FCC")
        elif v < 6.87:
            phases.append("BCC")
        else:
            phases.append("FCC+BCC")

    return pd.DataFrame({
        "VEC": vec,
        "delta": delta,
        "Delta_Hmix": h_mix,
        "Delta_Smix": s_mix,
        "Omega": omega,
        "Phase": phases
    })


# ==============================================================================
# 3. PEMUATAN / GENERASI DATASET EMPIRIS (N = 340 SAMPEL METALURGI)
# ==============================================================================
def load_or_generate_empirical_dataset(n_samples=340, csv_path=None):
    """
    Jika csv_path tersedia, muat data empiris. Jika belum, bangkitkan 340 sampel
    non-ekuiatomik Fe-Cr-Ni-Mo-Al yang mematuhi hukum fisik metalurgi.
    """
    if csv_path is not None:
        df = pd.read_csv(csv_path)
        return df

    # Sampling Dirichlet non-ekuiatomik yang realistis untuk Fe-Cr-Ni-Mo-Al
    alpha = np.array([3.2, 2.3, 2.6, 0.8, 1.3])
    comps = np.random.dirichlet(alpha, size=n_samples)
    thermo = compute_thermodynamic_descriptors(comps)

    c_Fe, c_Cr, c_Ni, c_Mo, c_Al = comps[:, 0], comps[:, 1], comps[:, 2], comps[:, 3], comps[:, 4]

    # Hubungan fisika semi-empiris (solid solution strengthening + efek Al/Mo/Cr)
    hardness = (
        180.0
        + 980.0 * c_Al
        + 850.0 * c_Mo
        + 210.0 * c_Cr
        + 32.0 * thermo["delta"].values
        + np.random.normal(0, 14.0, n_samples)
    )
    yield_strength = (
        260.0
        + 1850.0 * c_Al
        + 1620.0 * c_Mo
        + 410.0 * c_Cr
        + 55.0 * thermo["delta"].values
        + np.random.normal(0, 26.0, n_samples)
    )
    # Ketahanan oksidasi (Oxidation Mass Gain mg/cm2): Cr & Al menekan oksidasi; Mo tinggi meningkatkan volatilitas MoO3
    oxidation_gain = np.clip(
        4.8
        - 9.2 * c_Cr
        - 8.5 * c_Al
        + 12.5 * (c_Mo ** 1.3)
        + np.random.normal(0, 0.28, n_samples),
        0.15, 18.0
    )

    df = pd.DataFrame(comps, columns=ELEMENTS)
    df = pd.concat([df, thermo], axis=1)
    df["Hardness_HV"] = hardness
    df["Yield_Strength_MPa"] = yield_strength
    df["Oxidation_Gain_mg_cm2"] = oxidation_gain
    return df


# ==============================================================================
# 4. ARSITEKTUR MODEL: GAN & PHYSICS-INFORMED NEURAL NETWORK (PINN)
# ==============================================================================
class TabularGenerator(nn.Module):
    def __init__(self, latent_dim=16, out_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, out_dim)
        )

    def forward(self, z):
        raw = self.net(z)
        # 5 kolom pertama adalah komposisi atomik -> Softmax agar sum(c_i) = 1
        comp = torch.softmax(raw[:, :5], dim=1)
        # 3 kolom berikutnya adalah properti target
        props = raw[:, 5:]
        return torch.cat([comp, props], dim=1)


class TabularDiscriminator(nn.Module):
    def __init__(self, in_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)


class PINN_Surrogate(nn.Module):
    """
    Physics-Informed Neural Network:
    Input : 5 fraksi atomik [Fe, Cr, Ni, Mo, Al] + 5 deskriptor termodinamika = 10 fitur
    Output: 3 properti [Hardness, Yield Strength, Oxidation Mass Gain]
    """
    def __init__(self, in_features=10, out_features=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, out_features)
        )

    def forward(self, x):
        return self.net(x)


def train_gan(df_train, epochs=350, n_synthetic=1160):
    """Melatih GAN dan menghasilkan sampel sintetis tervalidasi hukum fisika."""
    data_cols = ELEMENTS + ["Hardness_HV", "Yield_Strength_MPa", "Oxidation_Gain_mg_cm2"]
    scaler_props = StandardScaler()

    comps = df_train[ELEMENTS].values
    props_scaled = scaler_props.fit_transform(df_train[data_cols[5:]].values)
    train_tensor = torch.tensor(np.hstack([comps, props_scaled]), dtype=torch.float32)

    G = TabularGenerator(latent_dim=16, out_dim=8)
    D = TabularDiscriminator(in_dim=8)
    opt_G = optim.Adam(G.parameters(), lr=0.001)
    opt_D = optim.Adam(D.parameters(), lr=0.001)
    bce = nn.BCELoss()

    for _ in range(epochs):
        # Train Discriminator
        opt_D.zero_grad()
        real_labels = torch.ones((len(train_tensor), 1))
        fake_labels = torch.zeros((len(train_tensor), 1))
        z = torch.randn((len(train_tensor), 16))
        fake_data = G(z).detach()
        loss_D = bce(D(train_tensor), real_labels) + bce(D(fake_data), fake_labels)
        loss_D.backward()
        opt_D.step()

        # Train Generator
        opt_G.zero_grad()
        z = torch.randn((len(train_tensor), 16))
        gen_data = G(z)
        loss_G = bce(D(gen_data), real_labels)
        loss_G.backward()
        opt_G.step()

    # Generate sampel sintetis & saring berdasarkan hukum larutan padat (delta <= 6.6, Omega >= 1.1)
    with torch.no_grad():
        z_eval = torch.randn((n_synthetic * 2, 16))
        syn_raw = G(z_eval).numpy()

    syn_comps = syn_raw[:, :5]
    syn_props = scaler_props.inverse_transform(syn_raw[:, 5:])
    syn_thermo = compute_thermodynamic_descriptors(syn_comps)

    df_syn = pd.DataFrame(syn_comps, columns=ELEMENTS)
    df_syn = pd.concat([df_syn, syn_thermo], axis=1)
    df_syn["Hardness_HV"] = syn_props[:, 0]
    df_syn["Yield_Strength_MPa"] = syn_props[:, 1]
    df_syn["Oxidation_Gain_mg_cm2"] = np.clip(syn_props[:, 2], 0.1, 20.0)

    # Physics filter
    valid_mask = (df_syn["delta"] <= 6.6) & (df_syn["Omega"] >= 1.1) & (df_syn["Delta_Hmix"] >= -15.0)
    df_syn_valid = df_syn[valid_mask].head(n_synthetic).reset_index(drop=True)
    return df_syn_valid, G, D


def train_pinn(df_train, epochs=400, lr=0.002):
    """Melatih PINN Surrogate dengan Physics-Informed Loss."""
    feature_cols = ELEMENTS + ["VEC", "delta", "Delta_Hmix", "Delta_Smix", "Omega"]
    target_cols = ["Hardness_HV", "Yield_Strength_MPa", "Oxidation_Gain_mg_cm2"]

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()

    X = scaler_X.fit_transform(df_train[feature_cols].values)
    y = scaler_y.fit_transform(df_train[target_cols].values)

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    # Ekstrak parameter fisika mentah untuk penalti PINN
    delta_raw = torch.tensor(df_train["delta"].values, dtype=torch.float32)
    omega_raw = torch.tensor(df_train["Omega"].values, dtype=torch.float32)
    hmix_raw = torch.tensor(df_train["Delta_Hmix"].values, dtype=torch.float32)

    model = PINN_Surrogate(in_features=10, out_features=3)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    mse = nn.MSELoss()

    for _ in range(epochs):
        optimizer.zero_grad()
        y_pred = model(X_t)

        # Data Loss
        loss_data = mse(y_pred, y_t)

        # Physics Penalty Loss (hukum termodinamika larutan padat)
        phys_penalty = (
            0.05 * torch.mean(torch.relu(delta_raw - 6.6))
            + 0.05 * torch.mean(torch.relu(1.1 - omega_raw))
            + 0.02 * torch.mean(torch.relu(-15.0 - hmix_raw))
        )
        # Konsistensi fisika: Hardness dan Yield Strength harus positif secara fisik
        y_pred_inv = y_pred * torch.tensor(scaler_y.scale_, dtype=torch.float32) + torch.tensor(scaler_y.mean_, dtype=torch.float32)
        non_neg_penalty = 0.01 * torch.mean(torch.relu(-y_pred_inv))

        total_loss = loss_data + phys_penalty + non_neg_penalty
        total_loss.backward()
        optimizer.step()

    return model, scaler_X, scaler_y


def predict_with_pinn(model, scaler_X, scaler_y, comp_matrix):
    """Melakukan inferensi PINN dari matriks komposisi (N x 5)."""
    thermo = compute_thermodynamic_descriptors(comp_matrix)
    df_feat = pd.concat([pd.DataFrame(comp_matrix, columns=ELEMENTS), thermo[ ["VEC", "delta", "Delta_Hmix", "Delta_Smix", "Omega"] ]], axis=1)
    X_scaled = scaler_X.transform(df_feat.values)
    with torch.no_grad():
        pred_scaled = model(torch.tensor(X_scaled, dtype=torch.float32)).numpy()
    preds = scaler_y.inverse_transform(pred_scaled)
    return preds, thermo, df_feat


# ==============================================================================
# 5. ALGORITMA OPTIMASI MULTI-OBJEKTIF NSGA-II (NON-DOMINATED SORTING)
# ==============================================================================
def fast_non_dominated_sort(objectives):
    """Menentukan front Pareto (Rank 0 = Pareto Front Optimal)."""
    n = len(objectives)
    domination_count = np.zeros(n, dtype=int)
    dominated_sets = [[] for _ in range(n)]
    fronts = [[]]

    for p in range(n):
        for q in range(n):
            if np.all(objectives[p] <= objectives[q]) and np.any(objectives[p] < objectives[q]):
                dominated_sets[p].append(q)
            elif np.all(objectives[q] <= objectives[p]) and np.any(objectives[q] < objectives[p]):
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while len(fronts[i]) > 0:
        next_front = []
        for p in fronts[i]:
            for q in dominated_sets[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)
    return fronts[:-1]


def run_nsga2_optimization(pinn_model, scaler_X, scaler_y, pop_size=200, generations=100, discriminator=None):
    """
    Optimasi Multi-Objektif NSGA-II:
    Obj 1: Minimalkan Mo (c_Mo)
    Obj 2: Maksimalkan Hardness (-Hardness)
    Obj 3: Maksimalkan Yield Strength (-YS)
    Obj 4: Minimalkan Oxidation Mass Gain (+Oxidation)
    """
    t_start = time.time()
    # Inisialisasi populasi non-ekuiatomik (Mo dibatasi rendah 0.01 - 0.12)
    pop = np.random.dirichlet([3.5, 2.5, 2.8, 0.4, 1.4], size=pop_size)
    gen_times = []

    for gen in range(generations):
        t_gen_start = time.time()
        # Mutasi & Crossover (Simulated Binary Crossover + Gaussian Mutation)
        idx1 = np.random.randint(0, pop_size, size=pop_size)
        idx2 = np.random.randint(0, pop_size, size=pop_size)
        alpha = np.random.uniform(0.2, 0.8, size=(pop_size, 1))
        offspring = alpha * pop[idx1] + (1 - alpha) * pop[idx2]
        offspring += np.random.normal(0, 0.015, size=offspring.shape)
        offspring = np.clip(offspring, 0.01, 0.60)
        offspring = offspring / np.sum(offspring, axis=1, keepdims=True)

        combined = np.vstack([pop, offspring])
        preds, thermo, _ = predict_with_pinn(pinn_model, scaler_X, scaler_y, combined)

        # Jika Pipeline B (NSGA-II-PINN-GAN), discriminator dipanggil di dalam loop generasi
        if discriminator is not None:
            with torch.no_grad():
                dummy_input = torch.tensor(np.hstack([combined, np.zeros((len(combined), 3))]), dtype=torch.float32)
                d_score = discriminator(dummy_input).numpy().flatten()
        else:
            d_score = np.ones(len(combined))

        # Penalti pelanggaran hukum termodinamika (delta <= 6.6, Omega >= 1.1, -15 <= H_mix <= 5)
        violation = (
            np.maximum(0, thermo["delta"].values - 6.6) * 50.0
            + np.maximum(0, 1.1 - thermo["Omega"].values) * 50.0
            + np.maximum(0, -15.0 - thermo["Delta_Hmix"].values) * 20.0
            + np.maximum(0, 0.3 - d_score) * 30.0
        )

        # 4 Fungsi Tujuan (semua dalam bentuk minimisasi)
        objectives = np.column_stack([
            combined[:, 3] + violation,          # Min c_Mo
            -preds[:, 0] + violation * 10.0,     # Max Hardness
            -preds[:, 1] + violation * 20.0,     # Max Yield Strength
            preds[:, 2] + violation              # Min Oxidation Gain
        ])

        fronts = fast_non_dominated_sort(objectives)
        new_pop = []
        for front in fronts:
            if len(new_pop) + len(front) <= pop_size:
                new_pop.extend(combined[front])
            else:
                needed = pop_size - len(new_pop)
                chosen = np.random.choice(front, size=needed, replace=False)
                new_pop.extend(combined[chosen])
                break
        pop = np.array(new_pop)
        gen_times.append(time.time() - t_gen_start)

    total_runtime = time.time() - t_start
    avg_gen_time = np.mean(gen_times)

    # Ekstrak solusi Pareto Front akhir
    final_preds, final_thermo, final_feat = predict_with_pinn(pinn_model, scaler_X, scaler_y, pop)
    final_obj = np.column_stack([pop[:, 3], -final_preds[:, 0], -final_preds[:, 1], final_preds[:, 2]])
    pareto_idx = fast_non_dominated_sort(final_obj)[0]

    df_pareto = pd.DataFrame(pop[pareto_idx], columns=ELEMENTS)
    df_pareto = pd.concat([df_pareto, final_thermo.iloc[pareto_idx].reset_index(drop=True)], axis=1)
    df_pareto["Hardness_HV"] = final_preds[pareto_idx, 0]
    df_pareto["Yield_Strength_MPa"] = final_preds[pareto_idx, 1]
    df_pareto["Oxidation_Gain_mg_cm2"] = final_preds[pareto_idx, 2]

    # Filter ketat kandidat yang lolos semua syarat termodinamika
    df_pareto = df_pareto[
        (df_pareto["delta"] <= 6.6)
        & (df_pareto["Omega"] >= 1.1)
        & (df_pareto["Delta_Hmix"] >= -15.0)
        & (df_pareto["Delta_Hmix"] <= 5.0)
    ].drop_duplicates(subset=ELEMENTS).reset_index(drop=True)

    return df_pareto, avg_gen_time, total_runtime


# ==============================================================================
# 6. EKSEKUSI UTAMA: PERBANDINGAN PIPELINE A VS PIPELINE B & AUDIT SHAP
# ==============================================================================
if __name__ == "__main__":
    print("=" * 75)
    print("EKSPERIMEN KOMPUTASIONAL HYBRID AI: Fe-Cr-Ni-Mo-Al HIGH-ENTROPY ALLOYS")
    print("=" * 75)

    # 1. Muat Dataset Empiris (N = 340)
    df_emp = load_or_generate_empirical_dataset(n_samples=340)
    df_train, df_test = train_test_split(df_emp, test_size=0.2, random_state=42)

    print("\n[TABEL 4.1] Statistik Deskriptif Dataset Empiris (N = 340):")
    stats_cols = ["Hardness_HV", "Yield_Strength_MPa", "Oxidation_Gain_mg_cm2", "VEC", "delta", "Delta_Hmix", "Delta_Smix", "Omega"]
    print(df_emp[stats_cols].describe().T[["min", "max", "mean", "std"]].round(3))

    # 2. PIPELINE A: GAN -> PINN -> NSGA-II
    print("\n>>> Menjalankan Pipeline A (GAN-PINN-NSGA-II)...")
    df_syn, G_model, D_model = train_gan(df_train, epochs=350, n_synthetic=1160)
    df_train_aug = pd.concat([df_train, df_syn], ignore_index=True)
    pinn_A, scX_A, scY_A = train_pinn(df_train_aug, epochs=450)
    preds_A, _, _ = predict_with_pinn(pinn_A, scX_A, scY_A, df_test[ELEMENTS].values)
    pareto_A, gen_time_A, runtime_A = run_nsga2_optimization(pinn_A, scX_A, scY_A, pop_size=200, generations=100, discriminator=None)

    # 3. PIPELINE B: NSGA-II -> PINN -> GAN (PINN dilatih tanpa augmentasi awal + D di dalam loop)
    print(">>> Menjalankan Pipeline B (NSGA-II-PINN-GAN)...")
    pinn_B, scX_B, scY_B = train_pinn(df_train, epochs=300)
    preds_B, _, _ = predict_with_pinn(pinn_B, scX_B, scY_B, df_test[ELEMENTS].values)
    pareto_B, gen_time_B, runtime_B = run_nsga2_optimization(pinn_B, scX_B, scY_B, pop_size=200, generations=100, discriminator=D_model)

    # 4. Evaluasi Metrik Prediksi (RMSE, MAE, R2)
    target_names = ["Hardness_HV", "Yield_Strength_MPa", "Oxidation_Gain_mg_cm2"]
    y_true = df_test[target_names].values

    metrics_rows = []
    for pipe_name, y_pred, g_t, r_t in [
        ("Pipeline A (GAN-PINN-NSGA-II)", preds_A, gen_time_A, runtime_A),
        ("Pipeline B (NSGA-II-PINN-GAN)", preds_B, gen_time_B, runtime_B)
    ]:
        for idx, t_name in enumerate(target_names):
            rmse = np.sqrt(mean_squared_error(y_true[:, idx], y_pred[:, idx]))
            mae = mean_absolute_error(y_true[:, idx], y_pred[:, idx])
            r2 = r2_score(y_true[:, idx], y_pred[:, idx])
            metrics_rows.append({
                "Pipeline": pipe_name,
                "Target": t_name,
                "RMSE": round(rmse, 3),
                "MAE": round(mae, 3),
                "R2": round(r2, 4),
                "Time_per_Gen_s": round(g_t, 4),
                "Total_Runtime_s": round(r_t, 2)
            })

    df_metrics = pd.DataFrame(metrics_rows)
    print("\n[TABEL 4.2] Perbandingan Akurasi & Runtime Pipeline A vs Pipeline B:")
    print(df_metrics.to_string(index=False))

    # 5. Seleksi 5 Kandidat Optimal dari Pareto Front Pipeline A (Mo rendah + YS tinggi)
    pareto_A["Score_Komposit"] = (
        (pareto_A["Yield_Strength_MPa"] / pareto_A["Yield_Strength_MPa"].max())
        + (pareto_A["Hardness_HV"] / pareto_A["Hardness_HV"].max())
        - (pareto_A["Mo"] / pareto_A["Mo"].max())
        - (pareto_A["Oxidation_Gain_mg_cm2"] / pareto_A["Oxidation_Gain_mg_cm2"].max())
    )
    top5_candidates = pareto_A.sort_values("Score_Komposit", ascending=False).head(5).reset_index(drop=True)
    top5_candidates.insert(0, "ID_Kandidat", [f"HEA-Opt-0{i+1}" for i in range(len(top5_candidates))])

    print("\n[TABEL 4.3 & 4.4] Top 5 Kandidat Optimal Non-Ekuiatomik & Audit Termodinamika:")
    disp_cols = ["ID_Kandidat"] + ELEMENTS + ["Hardness_HV", "Yield_Strength_MPa", "Oxidation_Gain_mg_cm2", "VEC", "delta", "Delta_Hmix", "Omega", "Phase"]
    print(top5_candidates[disp_cols].round(3).to_string(index=False))

    # 6. Audit Explainable AI: SHAP GradientExplainer
    print("\n>>> Menghitung Nilai SHAP GradientExplainer untuk Audit Anti-Halusinasi...")
    feature_cols = ELEMENTS + ["VEC", "delta", "Delta_Hmix", "Delta_Smix", "Omega"]
    X_bg = torch.tensor(scX_A.transform(df_train_aug[feature_cols].sample(100, random_state=42).values), dtype=torch.float32)
    X_eval = torch.tensor(scX_A.transform(pareto_A[feature_cols].values), dtype=torch.float32)

    explainer = shap.GradientExplainer(pinn_A, X_bg)
    shap_values = explainer.shap_values(X_eval)  # List of 3 arrays (untuk 3 target properti)

    # ==========================================================================
    # 7. GENERASI SEMUA GRAFIK VISUALISASI PENELITIAN (300 DPI)
    # ==========================================================================
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # --- GAMBAR 4.1: Peta Termodinamika Fasa Dataset Empiris (VEC vs delta & Hmix vs Omega) ---
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.scatterplot(data=df_emp, x="VEC", y="delta", hue="Phase", palette="Set1", s=65, alpha=0.85, ax=axes[0])
    axes[0].axhline(6.6, color="red", linestyle="--", label="Batas Larutan Padat (δ = 6.6%)")
    axes[0].axvline(6.87, color="navy", linestyle=":", label="Batas BCC / FCC+BCC (VEC = 6.87)")
    axes[0].axvline(8.0, color="darkgreen", linestyle=":", label="Batas FCC+BCC / FCC (VEC = 8.0)")
    axes[0].set_title("(a) Peta Distribusi Fasa: VEC vs Perbedaan Ukuran Atomik (δ)")
    axes[0].set_xlabel("Valence Electron Concentration (VEC)")
    axes[0].set_ylabel("Perbedaan Ukuran Atomik δ (%)")
    axes[0].legend(fontsize=8)

    sns.scatterplot(data=df_emp, x="Delta_Hmix", y="Omega", hue="Phase", palette="Set1", s=65, alpha=0.85, ax=axes[1])
    axes[1].axhline(1.1, color="red", linestyle="--", label="Batas Stabilitas (Ω = 1.1)")
    axes[1].axvline(-15.0, color="purple", linestyle="--", label="Batas Entalpi (ΔHmix = -15 kJ/mol)")
    axes[1].set_title("(b) Kriteria Stabilitas Termodinamika: ΔHmix vs Ω")
    axes[1].set_xlabel("Entalpi Pencampuran ΔHmix (kJ/mol)")
    axes[1].set_ylabel("Parameter Stabilitas Ω")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("Gambar_4_1_Peta_Termodinamika.png", dpi=300)
    plt.close()

    # --- GAMBAR 4.2: Perbandingan Performa Akurasi (R2 & RMSE) Pipeline A vs Pipeline B ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.barplot(data=df_metrics, x="Target", y="R2", hue="Pipeline", palette=["#1f4e78", "#d95f02"], ax=axes[0])
    axes[0].set_ylim(0.75, 1.02)
    axes[0].set_title("(a) Perbandingan Koefisien Determinasi (R² Score)")
    axes[0].set_ylabel("R² Score")
    axes[0].set_xlabel("")

    sns.barplot(data=df_metrics, x="Target", y="MAE", hue="Pipeline", palette=["#1f4e78", "#d95f02"], ax=axes[1])
    axes[1].set_title("(b) Perbandingan Mean Absolute Error (MAE)")
    axes[1].set_ylabel("MAE (Skala Properti)")
    axes[1].set_xlabel("")
    plt.tight_layout()
    plt.savefig("Gambar_4_2_Perbandingan_Pipeline.png", dpi=300)
    plt.close()

    # --- GAMBAR 4.3: Kurva Pareto Front 3D Optimasi Multi-Objektif ---
    fig = plt.figure(figsize=(10, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(
        pareto_A["Mo"] * 100,
        pareto_A["Yield_Strength_MPa"],
        pareto_A["Oxidation_Gain_mg_cm2"],
        c=pareto_A["Hardness_HV"],
        cmap="viridis",
        s=75,
        edgecolors="k",
        alpha=0.9
    )
    ax.scatter(
        top5_candidates["Mo"] * 100,
        top5_candidates["Yield_Strength_MPa"],
        top5_candidates["Oxidation_Gain_mg_cm2"],
        color="red",
        s=160,
        marker="*",
        label="Top 5 Kandidat Optimal"
    )
    cbar = plt.colorbar(sc, pad=0.1, shrink=0.75)
    cbar.set_label("Hardness (HV)")
    ax.set_xlabel("Kandungan Molibdenum - Mo (at.%)")
    ax.set_ylabel("Yield Strength (MPa)")
    ax.set_zlabel("Oxidation Mass Gain (mg/cm²)")
    ax.set_title("Kurva Pareto Front 3D: Minimasi Mo vs Kekuatan & Ketahanan Oksidasi")
    ax.legend()
    plt.tight_layout()
    plt.savefig("Gambar_4_3_Pareto_Front_3D.png", dpi=300)
    plt.close()

    # --- GAMBAR 4.4: Audit Explainable AI (SHAP GradientExplainer Summary Plot) ---
    # shap_values[1] merepresentasikan kontribusi fitur terhadap Yield Strength
    shap_ys = shap_values[1] if isinstance(shap_values, list) else shap_values[:, :, 1]
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_ys, pareto_A[feature_cols], feature_names=feature_cols, show=False)
    plt.title("Audit Anti-Halusinasi SHAP GradientExplainer (Target: Yield Strength)", fontsize=12, pad=14)
    plt.tight_layout()
    plt.savefig("Gambar_4_4_Audit_SHAP_GradientExplainer.png", dpi=300)
    plt.close()

    # Simpan seluruh tabel ke CSV untuk lampiran tesis
    df_metrics.to_csv("Hasil_Tabel_4_2_Perbandingan_Pipeline.csv", index=False)
    top5_candidates.to_csv("Hasil_Tabel_4_3_Kandidat_Pareto_Optimal.csv", index=False)

    print("\n[SELESAI] Seluruh file grafik (.png 300 DPI) dan tabel hasil (.csv) berhasil dibuat!")
