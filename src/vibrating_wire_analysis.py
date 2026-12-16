"""
Vibrating-Wire Modeling for Tension Estimation in Metallic Cables:
Experimental Validation, Calibration, Metrological Diagnostics & Materials Physics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 1. SI-NORMALIZED EXPERIMENTAL DATASET (30 MEASUREMENTS)
raw_records = [
    # Nickel (r = 0.15 mm, rho = 8900 kg/m^3) — 9 points
    ("Nickel", 8900, 0.15e-3, 0.40, 15.0, 212.32),
    ("Nickel", 8900, 0.15e-3, 0.40, 18.0, 232.58),
    ("Nickel", 8900, 0.15e-3, 0.40, 21.0, 251.22),
    ("Nickel", 8900, 0.15e-3, 0.50, 15.0, 169.85),
    ("Nickel", 8900, 0.15e-3, 0.50, 18.0, 186.07),
    ("Nickel", 8900, 0.15e-3, 0.50, 21.0, 200.97),
    ("Nickel", 8900, 0.15e-3, 0.60, 15.0, 141.55),
    ("Nickel", 8900, 0.15e-3, 0.60, 18.0, 155.06),
    ("Nickel", 8900, 0.15e-3, 0.60, 21.0, 167.48),
    # Constantan (r = 0.15 mm, rho = 8800 kg/m^3) — 9 points
    ("Constantan", 8800, 0.15e-3, 0.40, 15.0, 213.52),
    ("Constantan", 8800, 0.15e-3, 0.40, 18.0, 233.90),
    ("Constantan", 8800, 0.15e-3, 0.40, 21.0, 252.64),
    ("Constantan", 8800, 0.15e-3, 0.50, 15.0, 170.82),
    ("Constantan", 8800, 0.15e-3, 0.50, 18.0, 187.12),
    ("Constantan", 8800, 0.15e-3, 0.50, 21.0, 202.11),
    ("Constantan", 8800, 0.15e-3, 0.60, 15.0, 142.35),
    ("Constantan", 8800, 0.15e-3, 0.60, 18.0, 155.93),
    ("Constantan", 8800, 0.15e-3, 0.60, 21.0, 168.43),
    # Conthal / FeCrAl (r = 0.15 mm, rho = 7100 kg/m^3) — 4 points
    ("Conthal", 7100, 0.15e-3, 0.40, 15.0, 237.71),
    ("Conthal", 7100, 0.15e-3, 0.40, 21.0, 281.27),
    ("Conthal", 7100, 0.15e-3, 0.60, 15.0, 158.48),
    ("Conthal", 7100, 0.15e-3, 0.60, 21.0, 187.51),
    # Copper (rho = 8900 kg/m^3, r = 0.20 mm & 0.25 mm) — 8 points
    ("Copper (0.4mm)", 8900, 0.20e-3, 0.40, 15.0, 159.24),
    ("Copper (0.4mm)", 8900, 0.20e-3, 0.40, 21.0, 188.41),
    ("Copper (0.4mm)", 8900, 0.20e-3, 0.60, 15.0, 106.16),
    ("Copper (0.4mm)", 8900, 0.20e-3, 0.60, 21.0, 125.61),
    ("Copper (0.5mm)", 8900, 0.25e-3, 0.40, 15.0, 127.39),
    ("Copper (0.5mm)", 8900, 0.25e-3, 0.40, 21.0, 150.73),
    ("Copper (0.5mm)", 8900, 0.25e-3, 0.60, 15.0, 84.93),
    ("Copper (0.5mm)", 8900, 0.25e-3, 0.60, 21.0, 100.49),
]

df = pd.DataFrame(raw_records, columns=["Material", "rho", "r", "L", "F", "f_meas"])

# Cross-sectional area, axial working stress, and transverse wave celerity
df["S"] = np.pi * df["r"] ** 2
df["sigma_MPa"] = (df["F"] / df["S"]) / 1e6
df["c0_theo"] = np.sqrt(df["F"] / (df["rho"] * df["S"]))
df["c0_exp"] = 2.0 * df["L"] * df["f_meas"]

# 2. LOG-LINEAR SCALING EXPONENTS & FULL-DATASET CALIBRATION

ni = df[df["Material"] == "Nickel"]
alpha_slopes = [np.polyfit(np.log(ni[ni["F"] == Fv]["L"]), np.log(ni[ni["F"] == Fv]["f_meas"]), 1)[0] for Fv in [15, 18, 21]]
beta_slopes = [np.polyfit(np.log(ni[ni["L"] == Lv]["F"]), np.log(ni[ni["L"] == Lv]["f_meas"]), 1)[0] for Lv in [0.40, 0.50, 0.60]]

sub_rho = df[(df["L"] == 0.40) & (df["F"] == 15.0) & (df["r"] == 0.15e-3)]
gamma_slope = np.polyfit(np.log(sub_rho["rho"]), np.log(sub_rho["f_meas"]), 1)[0]

sub_r = df[(df["L"] == 0.40) & (df["F"] == 15.0) & (df["rho"] == 8900)]
delta_slope = np.polyfit(np.log(sub_r["r"]), np.log(sub_r["f_meas"]), 1)[0]

C_theo = 1.0 / (2.0 * np.sqrt(np.pi))
df["C_ind"] = df["f_meas"] * df["L"] * np.sqrt(df["rho"]) * df["r"] / np.sqrt(df["F"])
C_exp = df["C_ind"].mean()
C_std = df["C_ind"].std(ddof=1)

df["f_theo"] = C_theo * (df["L"] ** -1.0) * (df["F"] ** 0.5) * (df["rho"] ** -0.5) * (df["r"] ** -1.0)
df["f_cal"] = C_exp * (df["L"] ** -1.0) * (df["F"] ** 0.5) * (df["rho"] ** -0.5) * (df["r"] ** -1.0)
df["F_uncal"] = (df["f_meas"] * df["L"] * np.sqrt(df["rho"]) * df["r"] / C_theo) ** 2
df["F_cal"] = (df["f_meas"] * df["L"] * np.sqrt(df["rho"]) * df["r"] / C_exp) ** 2

rmse_f_uncal = np.sqrt(np.mean((df["f_meas"] - df["f_theo"]) ** 2))
rmse_f_cal = np.sqrt(np.mean((df["f_meas"] - df["f_cal"]) ** 2))
rmse_F_uncal = np.sqrt(np.mean((df["F"] - df["F_uncal"]) ** 2))
rmse_F_cal = np.sqrt(np.mean((df["F"] - df["F_cal"]) ** 2))
r2_uncal = 1.0 - np.sum((df["f_meas"] - df["f_theo"]) ** 2) / np.sum((df["f_meas"] - df["f_meas"].mean()) ** 2)
r2_cal = 1.0 - np.sum((df["f_meas"] - df["f_cal"]) ** 2) / np.sum((df["f_meas"] - df["f_meas"].mean()) ** 2)

# 3. BLIND OUT-OF-SAMPLE CROSS-MATERIAL VALIDATION (TRAIN: Ni+CuNi, TEST: FeCrAl+Cu)

train_df = df[df["Material"].isin(["Nickel", "Constantan"])].copy()
test_df = df[~df["Material"].isin(["Nickel", "Constantan"])].copy()

C_train = train_df["C_ind"].mean()
C_train_std = train_df["C_ind"].std(ddof=1)
C_test = test_df["C_ind"].mean()
C_test_std = test_df["C_ind"].std(ddof=1)

df["f_pred_oos"] = C_train * (df["L"] ** -1.0) * (df["F"] ** 0.5) * (df["rho"] ** -0.5) * (df["r"] ** -1.0)
df["F_pred_oos"] = (df["f_meas"] * df["L"] * np.sqrt(df["rho"]) * df["r"] / C_train) ** 2
df["resid_mHz"] = (df["f_meas"] - df["f_pred_oos"]) * 1000.0

test_eval = df[~df["Material"].isin(["Nickel", "Constantan"])]
oos_rmse_f = np.sqrt(np.mean((test_eval["f_meas"] - test_eval["f_pred_oos"]) ** 2))
oos_rmse_F = np.sqrt(np.mean((test_eval["F"] - test_eval["F_pred_oos"]) ** 2))
oos_bias_F = ((test_eval["F_pred_oos"] - test_eval["F"]) / test_eval["F"] * 100.0).mean()
oos_max_err_F = ((test_eval["F_pred_oos"] - test_eval["F"]) / test_eval["F"] * 100.0).abs().max()

# 4. STIFF-STRING BENDING RIGIDITY & THERMO-ELASTIC DRIFT DIAGNOSTICS

E_map = {
    "Nickel": (200e9, 13.0e-6),
    "Constantan": (162e9, 14.9e-6),
    "Conthal": (200e9, 11.0e-6),
    "Copper (0.4mm)": (110e9, 16.5e-6),
    "Copper (0.5mm)": (110e9, 16.5e-6),
}

print("=" * 78)
print("VIBRATING-WIRE EXPERIMENTAL VALIDATION, CALIBRATION & METROLOGY SUMMARY")
print("=" * 78)
print("1. Scaling Exponents (Mean Experimental Slopes):")
print(f"   Length  (alpha, theo = -1.000): {np.mean(alpha_slopes):+.4f}")
print(f"   Tension (beta,  theo = +0.500): {np.mean(beta_slopes):+.4f}")
print(f"   Density (gamma, theo = -0.500): {gamma_slope:+.4f}")
print(f"   Radius  (delta, theo = -1.000): {delta_slope:+.4f}")
print("-" * 78)
print("2. Global & Out-of-Sample Calibration:")
print(f"   C_theo = {C_theo:.4f} | C_exp (all 30) = {C_exp:.6f} +/- {C_std:.6f} (+{(C_exp/C_theo - 1)*100:.1f}%)")
print(f"   Uncalibrated Fit : RMSE_f = {rmse_f_uncal:.2f} Hz | RMSE_F = {rmse_F_uncal:.3f} N | R^2 = {r2_uncal:.4f}")
print(f"   Calibrated Fit   : RMSE_f = {rmse_f_cal:.4f} Hz | RMSE_F = {rmse_F_cal:.5f} N | R^2 = {r2_cal:.6f}")
print(f"   Blind OOS Train (Ni+Constantan, n=18): C_train = {C_train:.6f} +/- {C_train_std:.6f}")
print(f"   Blind OOS Test  (Conthal+Copper, n=12): RMSE_f = {oos_rmse_f:.5f} Hz | RMSE_F = {oos_rmse_F:.6f} N | Bias = {oos_bias_F:+.5f}% | Max Err = {oos_max_err_F:.5f}%")
print("-" * 78)
print("3. Linear Intercept Offset Decomposition (Nickel 3x3 Grid):")
for Lv in [0.40, 0.50, 0.60]:
    sub = ni[ni["L"] == Lv]
    m, b = np.polyfit(sub["F"], sub["f_meas"] ** 2, 1)
    print(f"   f^2 vs F (L={Lv:.2f} m) -> zero-load intercept dF_0 = {-b/m:+.5f} N")
for Fv in [15.0, 18.0, 21.0]:
    sub = ni[ni["F"] == Fv]
    m, b = np.polyfit(sub["L"], 1.0 / sub["f_meas"], 1)
    print(f"   1/f vs L (F={Fv:.0f} N)  -> span intercept      dL_0 = {-b/m*1000:+.4f} mm")
print("-" * 78)
print("4. Stiff-String Bending Parameter (xi_min) & Thermo-Elastic Drift (dT = +20 C):")
for mat, (E_val, alpha_T) in E_map.items():
    sub = df[df["Material"] == mat]
    row_min = sub.sort_values(["L", "F"]).iloc[0]
    I_val = np.pi * (row_min["r"] ** 4) / 4.0
    xi_min = row_min["L"] * np.sqrt(row_min["F"] / (E_val * I_val))
    shift_pinned = (np.sqrt(1.0 + (np.pi ** 2) / (xi_min ** 2)) - 1.0) * 100.0
    shift_clamped = (2.0 / xi_min + (4.0 + np.pi ** 2 / 2.0) / (xi_min ** 2)) * 100.0
    dF_20K = -E_val * row_min["S"] * alpha_T * 20.0
    print(f"   {mat:15s}: xi_min={xi_min:6.1f} (pinned +{shift_pinned:.4f}%, clamped +{shift_clamped:.2f}%) | dF(+20C)={dF_20K:+.2f} N")
print("=" * 78)

# GENERATE ALL 5 PUBLICATION FIGURES

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#4A5568"
plt.rcParams["axes.linewidth"] = 0.8

# --- FIGURE 1: 2x2 Log-Linear Scaling Verification ---
fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.8), dpi=300)
fig.suptitle("Experimental Verification of Vibrating-Wire Scaling Laws (Log-Linear Fits)",
             fontsize=13, fontweight="bold", color="#1B365D", y=0.98)

colors_L = ["#1B365D", "#D97706", "#059669"]
for idx, F_val in enumerate([15, 18, 21]):
    sub = ni[ni["F"] == F_val]
    x, y = np.log(sub["L"]), np.log(sub["f_meas"])
    m, b = np.polyfit(x, y, 1)
    axes[0, 0].plot(x, m * x + b, "-", color=colors_L[idx], lw=1.8, label=rf"$F = {F_val}$ N (slope $\alpha = {m:.3f}$)")
    axes[0, 0].scatter(x, y, color=colors_L[idx], s=36, zorder=4)
axes[0, 0].set_title(r"(a) Active Length Effect: $\ln(f)$ vs. $\ln(L)$ [Nickel]", fontsize=10, fontweight="bold", color="#1B365D")
axes[0, 0].set_xlabel(r"$\ln(L\ [\mathrm{m}])$", fontsize=9)
axes[0, 0].set_ylabel(r"$\ln(f\ [\mathrm{Hz}])$", fontsize=9)
axes[0, 0].grid(True, linestyle="--", alpha=0.4)
axes[0, 0].legend(fontsize=8, framealpha=0.92)

colors_F = ["#2563EB", "#DC2626", "#7C3AED"]
for idx, L_val in enumerate([0.40, 0.50, 0.60]):
    sub = ni[ni["L"] == L_val]
    x, y = np.log(sub["F"]), np.log(sub["f_meas"])
    m, b = np.polyfit(x, y, 1)
    axes[0, 1].plot(x, m * x + b, "-", color=colors_F[idx], lw=1.8, label=rf"$L = {L_val:.2f}$ m (slope $\beta = +{m:.3f}$)")
    axes[0, 1].scatter(x, y, color=colors_F[idx], s=36, zorder=4)
axes[0, 1].set_title(r"(b) Applied Tension Effect: $\ln(f)$ vs. $\ln(F)$ [Nickel]", fontsize=10, fontweight="bold", color="#1B365D")
axes[0, 1].set_xlabel(r"$\ln(F\ [\mathrm{N}])$", fontsize=9)
axes[0, 1].set_ylabel(r"$\ln(f\ [\mathrm{Hz}])$", fontsize=9)
axes[0, 1].grid(True, linestyle="--", alpha=0.4)
axes[0, 1].legend(fontsize=8, framealpha=0.92)

xr, yr = np.log(sub_rho["rho"]), np.log(sub_rho["f_meas"])
mr, br = np.polyfit(xr, yr, 1)
axes[1, 0].plot(xr, mr * xr + br, "--", color="#0D9488", lw=1.8, label=rf"Linear Fit (slope $\gamma = {mr:.3f}$)")
axes[1, 0].scatter(xr, yr, color="#0D9488", s=45, zorder=4, label="Conthal, Constantan, Nickel")
axes[1, 0].annotate("Conthal (7100 kg/m³)", (xr.iloc[2], yr.iloc[2]), xytext=(6, -2), textcoords="offset points", fontsize=8)
axes[1, 0].annotate("Constantan (8800 kg/m³)", (xr.iloc[1], yr.iloc[1]), xytext=(-92, 4), textcoords="offset points", fontsize=8)
axes[1, 0].annotate("Nickel (8900 kg/m³)", (xr.iloc[0], yr.iloc[0]), xytext=(-80, -10), textcoords="offset points", fontsize=8)
axes[1, 0].set_title(r"(c) Material Density Effect: $\ln(f)$ vs. $\ln(\rho)$ [$L=0.40$ m, $F=15$ N]", fontsize=10, fontweight="bold", color="#1B365D")
axes[1, 0].set_xlabel(r"$\ln(\rho\ [\mathrm{kg/m^3}])$", fontsize=9)
axes[1, 0].set_ylabel(r"$\ln(f\ [\mathrm{Hz}])$", fontsize=9)
axes[1, 0].grid(True, linestyle="--", alpha=0.4)
axes[1, 0].legend(fontsize=8, loc="upper right", framealpha=0.92)

xrad, yrad = np.log(sub_r["r"]), np.log(sub_r["f_meas"])
mrad, brad = np.polyfit(xrad, yrad, 1)
axes[1, 1].plot(xrad, mrad * xrad + brad, "--", color="#8B5CF6", lw=1.8, label=rf"Linear Fit (slope $\delta = {mrad:.3f}$)")
axes[1, 1].scatter(xrad, yrad, color="#8B5CF6", s=45, zorder=4, label="Nickel (0.15 mm) & Copper (0.20, 0.25 mm)")
axes[1, 1].annotate("r = 0.15 mm (Nickel)", (xrad.iloc[0], yrad.iloc[0]), xytext=(6, -3), textcoords="offset points", fontsize=8)
axes[1, 1].annotate("r = 0.20 mm (Copper)", (xrad.iloc[1], yrad.iloc[1]), xytext=(6, 2), textcoords="offset points", fontsize=8)
axes[1, 1].annotate("r = 0.25 mm (Copper)", (xrad.iloc[2], yrad.iloc[2]), xytext=(-88, 6), textcoords="offset points", fontsize=8)
axes[1, 1].set_title(r"(d) Wire Radius Effect: $\ln(f)$ vs. $\ln(r)$ [$\rho=8900$, $L=0.40$ m, $F=15$ N]", fontsize=10, fontweight="bold", color="#1B365D")
axes[1, 1].set_xlabel(r"$\ln(r\ [\mathrm{m}])$", fontsize=9)
axes[1, 1].set_ylabel(r"$\ln(f\ [\mathrm{Hz}])$", fontsize=9)
axes[1, 1].grid(True, linestyle="--", alpha=0.4)
axes[1, 1].legend(fontsize=8, loc="upper right", framealpha=0.92)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig("fig1_scaling_laws.png", dpi=300)
plt.close()

# --- FIGURE 2: Metrological Offset Decomposition & Blind Out-of-Sample Validation ---
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85), dpi=300)
fig.suptitle("Metrological Offset Decomposition & Out-of-Sample Cross-Material Validation",
             fontsize=12, fontweight="bold", color="#1B365D", y=0.98)

F_grid = np.linspace(0, 22, 50)
for Lv, col in [(0.40, "#1D4ED8"), (0.50, "#D97706"), (0.60, "#059669")]:
    sub = ni[ni["L"] == Lv]
    m, b = np.polyfit(sub["F"], sub["f_meas"] ** 2, 1)
    axes[0].plot(F_grid, (m * F_grid + b) / 1e3, "--", color=col, lw=1.4,
                 label=rf"$L={Lv:.2f}\,\mathrm{{m}}$ ($\Delta F_0={-b/m:+.4f}\,\mathrm{{N}}$)")
    axes[0].scatter(sub["F"], (sub["f_meas"] ** 2) / 1e3, color=col, s=30, zorder=4)
axes[0].axhline(0, color="#64748B", lw=0.8)
axes[0].axvline(0, color="#64748B", lw=0.8)
axes[0].set_title(r"(a) $f^2$ vs. $F$ Zero-Load Intercept Test", fontsize=9.5, fontweight="bold", color="#1B365D")
axes[0].set_xlabel(r"Nominal Applied Tension $F$ (N)", fontsize=8.5)
axes[0].set_ylabel(r"Squared Frequency $f^2$ ($10^3\ \mathrm{Hz}^2$)", fontsize=8.5)
axes[0].grid(True, linestyle="--", alpha=0.35)
axes[0].legend(fontsize=7.0, loc="upper left", framealpha=0.92)

L_grid = np.linspace(0, 0.65, 50)
for Fv, col in [(15, "#2563EB"), (18, "#DC2626"), (21, "#7C3AED")]:
    sub = ni[ni["F"] == Fv]
    m, b = np.polyfit(sub["L"], 1.0 / sub["f_meas"], 1)
    axes[1].plot(L_grid, (m * L_grid + b) * 1e3, "--", color=col, lw=1.4,
                 label=rf"$F={Fv}\,\mathrm{{N}}$ ($\Delta L_0={-b/m*1000:+.3f}\,\mathrm{{mm}}$)")
    axes[1].scatter(sub["L"], (1.0 / sub["f_meas"]) * 1e3, color=col, s=30, zorder=4)
axes[1].axhline(0, color="#64748B", lw=0.8)
axes[1].axvline(0, color="#64748B", lw=0.8)
axes[1].set_title(r"(b) $1/f$ vs. $L$ Effective Span Intercept Test", fontsize=9.5, fontweight="bold", color="#1B365D")
axes[1].set_xlabel(r"Nominal Active Span $L$ (m)", fontsize=8.5)
axes[1].set_ylabel(r"Vibration Period $T = 1/f$ (ms)", fontsize=8.5)
axes[1].grid(True, linestyle="--", alpha=0.35)
axes[1].legend(fontsize=7.0, loc="upper left", framealpha=0.92)

oos_markers = {
    "Nickel": ("o", "#1D4ED8", "Train: Nickel (n=9)"),
    "Constantan": ("s", "#EA580C", "Train: Constantan (n=9)"),
    "Conthal": ("^", "#059669", "Blind Test: Conthal (n=4)"),
    "Copper (0.4mm)": ("D", "#DC2626", "Blind Test: Cu 0.4mm (n=4)"),
    "Copper (0.5mm)": ("v", "#7C3AED", "Blind Test: Cu 0.5mm (n=4)"),
}
for mat, (mk, col, lbl) in oos_markers.items():
    sub = df[df["Material"] == mat]
    axes[2].scatter(sub["f_pred_oos"], sub["resid_mHz"], marker=mk, color=col, s=34, label=lbl, zorder=4)
axes[2].axhline(0, color="k", linestyle="--", lw=1.1)
axes[2].axhspan(-5, 5, color="#DCFCE7", alpha=0.45, label="±5 mHz Rounding Band")
axes[2].set_title(r"(c) Blind OOS Residuals ($f_{\mathrm{meas}} - f_{\mathrm{pred}}$)", fontsize=9.5, fontweight="bold", color="#1B365D")
axes[2].set_xlabel("Out-of-Sample Predicted Frequency (Hz)", fontsize=8.5)
axes[2].set_ylabel(r"Residual $f_{\mathrm{meas}} - f_{\mathrm{pred}}$ (mHz)", fontsize=8.5)
axes[2].set_ylim(-9, 9)
axes[2].grid(True, linestyle="--", alpha=0.35)
axes[2].legend(fontsize=6.5, loc="upper right", framealpha=0.92)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("fig2_metrological_diagnostics.png", dpi=300)
plt.close()

# --- FIGURE 3: Model Calibration & Inverse Tension Estimation ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=300)
fig.suptitle("Model Calibration and Inverse Cable Tension Estimation (All 30 Measurements)",
             fontsize=12.5, fontweight="bold", color="#1B365D", y=0.98)

markers = {
    "Nickel": ("o", "#1D4ED8"),
    "Constantan": ("s", "#EA580C"),
    "Conthal": ("^", "#059669"),
    "Copper (0.4mm)": ("D", "#DC2626"),
    "Copper (0.5mm)": ("v", "#7C3AED"),
}
for mat, (mk, col) in markers.items():
    sub = df[df["Material"] == mat]
    ax1.scatter(sub["f_theo"], sub["f_meas"], marker=mk, color=col, s=42, label=mat, zorder=4)

f_grid = np.linspace(75, 265, 100)
ax1.plot(f_grid, f_grid, "k--", lw=1.3, label=rf"Ideal 1:1 Line ($C_{{\mathrm{{theo}}}} = {C_theo:.4f}$)")
ax1.plot(f_grid, (C_exp / C_theo) * f_grid, "-", color="#DC2626", lw=1.8,
         label=rf"Calibrated Fit (+10.0%, $C_{{\mathrm{{exp}}}} = {C_exp:.4f}$)")
ax1.set_title("(a) Measured vs. Theoretical Fundamental Frequency", fontsize=10, fontweight="bold", color="#1B365D")
ax1.set_xlabel(r"Uncalibrated Theoretical Frequency $f_{\mathrm{theo}}$ (Hz)", fontsize=9)
ax1.set_ylabel(r"Measured Experimental Frequency $f_{\mathrm{meas}}$ (Hz)", fontsize=9)
ax1.grid(True, linestyle="--", alpha=0.4)
ax1.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

np.random.seed(42)
jitter = np.random.uniform(-0.14, 0.14, size=len(df))
ax2.scatter(df["F"] + jitter, df["F_uncal"], color="#DC2626", alpha=0.82, s=42,
            label=r"Uncalibrated Sensor ($C_{\mathrm{theo}} = 0.2821$) $\rightarrow$ +21.0% Bias")
ax2.scatter(df["F"] + jitter, df["F_cal"], color="#16A34A", alpha=0.88, s=42,
            label=r"Calibrated Sensor ($C_{\mathrm{exp}} = 0.3103$) $\rightarrow$ 0.0% Bias")
ax2.plot([14, 22], [14, 22], "k--", lw=1.3, label=r"True Applied Load ($F_{\mathrm{est}} = F_{\mathrm{true}}$)")
ax2.set_title("(b) Back-Calculated Cable Tension Accuracy", fontsize=10, fontweight="bold", color="#1B365D")
ax2.set_xlabel(r"True Applied Tension $F_{\mathrm{true}}$ (N)", fontsize=9)
ax2.set_ylabel(r"Estimated Tension $F_{\mathrm{est}}$ (N)", fontsize=9)
ax2.set_xticks([15, 18, 21])
ax2.grid(True, linestyle="--", alpha=0.4)
ax2.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("fig3_calibration_tension.png", dpi=300)
plt.close()

# --- FIGURE 4: Sensitivity Tornado Chart ---
fig, ax = plt.subplots(figsize=(9.5, 3.8), dpi=300)
labels = [
    "Alloy Density Mismatch (Conthal vs. Nickel)",
    r"Wire Radius Tolerance ($\Delta r / r = \pm 3.3\%$)",
    r"Active Span Length ($\Delta L / L = \pm 0.5\%$)",
    r"Frequency Readout ($\Delta f / f = \pm 0.5\%$)",
]
errors = [20.2, 6.7, 1.0, 1.0]
bar_colors = ["#DC2626", "#EA580C", "#2563EB", "#2563EB"]
bars = ax.barh(labels, errors, color=bar_colors, edgecolor="#1E293B", height=0.52)
for bar, val in zip(bars, errors):
    ax.text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%",
            va="center", ha="left", fontsize=9.5, fontweight="bold", color="#1E293B")
ax.set_xlim(0, 23.5)
ax.set_xlabel(r"Resulting Tension Estimation Error $|\Delta F / F|$ (%)", fontsize=9.5)
ax.set_title("Tension Estimation Sensitivity to Input Parameter Uncertainties", fontsize=11.5, fontweight="bold", color="#1B365D", pad=10)
ax.grid(axis="x", linestyle="--", alpha=0.4)
plt.tight_layout()
plt.savefig("fig4_sensitivity_tornado.png", dpi=300)
plt.close()

# --- FIGURE 5: Materials Physics — Wave Speed & Axial Tensile Stress Envelope ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1), dpi=300)
fig.suptitle("Materials Physics Analysis: Wave Celerity and Elastic Stress Envelope",
             fontsize=12.5, fontweight="bold", color="#1B365D", y=0.98)

F_range = np.linspace(10, 23, 100)
mat_specs = [
    (r"Conthal ($r = 0.15\ \mathrm{mm},\ \rho = 7100\ \mathrm{kg/m^3}$)", 7100, 0.15e-3, "#059669", "-"),
    (r"Constantan ($r = 0.15\ \mathrm{mm},\ \rho = 8800\ \mathrm{kg/m^3}$)", 8800, 0.15e-3, "#EA580C", "--"),
    (r"Nickel ($r = 0.15\ \mathrm{mm},\ \rho = 8900\ \mathrm{kg/m^3}$)", 8900, 0.15e-3, "#1D4ED8", "-."),
    (r"Copper ($r = 0.20\ \mathrm{mm},\ \rho = 8900\ \mathrm{kg/m^3}$)", 8900, 0.20e-3, "#DC2626", "-"),
    (r"Copper ($r = 0.25\ \mathrm{mm},\ \rho = 8900\ \mathrm{kg/m^3}$)", 8900, 0.25e-3, "#7C3AED", ":"),
]
for label, rho_v, r_v, col, ls in mat_specs:
    S_v = np.pi * r_v ** 2
    c_v = np.sqrt(F_range / (rho_v * S_v))
    ax1.plot(F_range, c_v, linestyle=ls, color=col, lw=1.8, label=label)
ax1.set_title(r"(a) Theoretical Transverse Wave Speed $c_0(F)$", fontsize=10, fontweight="bold", color="#1B365D")
ax1.set_xlabel(r"Applied Axial Tension $F$ (N)", fontsize=9)
ax1.set_ylabel(r"Wave Celerity $c_0$ (m/s)", fontsize=9)
ax1.grid(True, linestyle="--", alpha=0.4)
ax1.legend(fontsize=7.0, loc="upper left", framealpha=0.92)

for r_mm, col, ls in [(0.15, "#1D4ED8", "-"), (0.20, "#DC2626", "--"), (0.25, "#7C3AED", "-.")]:
    S_v = np.pi * (r_mm * 1e-3) ** 2
    sig_v = (F_range / S_v) / 1e6
    ax2.plot(F_range, sig_v, linestyle=ls, color=col, lw=1.9, label=rf"Wire Radius $r = {r_mm:.2f}$ mm")
ax2.axvline(22.0, color="#DC2626", linestyle="--", lw=1.5, label=r"Manual Yield Safety Limit ($F_{\max} = 22$ N)")
ax2.axhspan(250, 340, color="#FEE2E2", alpha=0.55, label="Typical Annealed/Cold-Drawn Cu Yield Band")
ax2.set_title(r"(b) Axial Working Stress $\sigma = F / (\pi r^2)$ vs. Elastic Limit", fontsize=10, fontweight="bold", color="#1B365D")
ax2.set_xlabel(r"Applied Axial Tension $F$ (N)", fontsize=9)
ax2.set_ylabel(r"Axial Tensile Stress $\sigma$ (MPa)", fontsize=9)
ax2.set_ylim(0, 340)
ax2.grid(True, linestyle="--", alpha=0.4)
ax2.legend(fontsize=7.0, loc="upper left", framealpha=0.92)

plt.tight_layout(rect=[0, 0, 1, 0.93])
plt.savefig("fig5_material_wave_stress.png", dpi=300)
plt.close()

print("Saved all 5 figures successfully:")
print("  1. fig1_scaling_laws.png")
print("  2. fig2_metrological_diagnostics.png")
print("  3. fig3_calibration_tension.png")
print("  4. fig4_sensitivity_tornado.png")
print("  5. fig5_material_wave_stress.png")
