# Vibrating-Wire Cable Tension Modeling & Calibration

An inverse physical sensor model and metrological calibration pipeline for non-contact cable tension estimation, validated across **30 optical-bench measurements** and **four metallic alloys** (Nickel, Constantan, Conthal, and Copper).

---

## Project Overview

Vibrating-wire transducers determine mechanical tension in civil infrastructure—such as bridge stay cables, dam anchors, and retaining tie-rods—by measuring the fundamental transverse vibration frequency of a taut metallic wire. However, relying on idealized textbook wave formulas introduces large force errors due to real boundary clamping stiffness, instrumentation scaling, and material tolerances.

This repository provides a reproducible Python analysis pipeline and full technical report that:
1. **Validates power-law frequency scaling** ($f \propto L^{-1} F^{0.5} \rho^{-0.5} r^{-1}$) via log-linear regression and proves via Euler–Bernoulli stiff-string theory that flexural bending shifts pinned-end frequencies by less than **0.07%**.
2. **Isolates and calibrates a +10.0% systematic boundary/dynamometer offset** ($C_{\text{exp}} = 0.3103 \pm 0.0001$ vs. $C_{\text{theo}} = 0.2821$), eliminating a **+21.0% tension overestimation bias**.
3. **Verifies cross-material generalization** through blind out-of-sample testing on unseen alloys and wire diameters, achieving a tension prediction RMSE of **0.00060 N (< 0.01% error)**.
4. **Benchmarks alloy selection and field robustness** via analytical uncertainty propagation and thermo-elastic drift modeling ($\Delta T = +20\,^\circ\text{C}$).

---

## Key Results

| Metric / Validation Test | Uncalibrated Textbook Model ($C_{\text{theo}} = 0.2821$) | Calibrated Sensor Model ($C_{\text{exp}} = 0.3103$) |
| :--- | :---: | :---: |
| **Scaling Exponent Relative Error** | < 0.1% across $L, F, \rho, r$ | < 0.1% across $L, F, \rho, r$ |
| **Mean Tension Estimation Bias** | +21.0% (Overestimate) | **0.00% (Unbiased)** |
| **Blind Out-of-Sample Frequency RMSE** ($n = 12$) | — | **0.0026 Hz** |
| **Blind Out-of-Sample Tension RMSE** ($n = 12$) | — | **0.00060 N (< 0.01% error)** |

---

## Visual Highlights

### 1. Model Calibration & Inverse Tension Accuracy
Comparing uncalibrated theoretical predictions against the calibrated sensor model across all 30 runs demonstrates complete elimination of the +21.0% overload bias:

![Model Calibration and Inverse Cable Tension Estimation](figures/fig3_calibration_tension.png)

### 2. Parameter Uncertainty Sensitivity Ranking
Propagating realistic field tolerances shows that geometric radius tolerance ($\pm 3.3\% \rightarrow \pm 6.7\%$ force error) and alloy density misidentification ($-20.2\%$) dominate tension uncertainty compared to frequency readout noise ($\pm 1.0\%$):

![Tension Estimation Sensitivity to Input Parameter Uncertainties](figures/fig4_sensitivity_tornado.png)

---

## Repository Structure

```text
├── data/
│   └── vibrating_wire_dataset_si.csv     # Audited & SI-normalized 30-run experimental dataset
├── figures/
│   ├── fig1_scaling_laws.png             # Log-linear regression fits for L, F, rho, and r
│   ├── fig2_metrological_diagnostics.png       # Zero-load/span intercept tests & blind OOS residuals
│   ├── fig3_calibration_tension.png      # Forward frequency fit & inverse tension recovery
│   ├── fig4_sensitivity_tornado.png              # Input parameter uncertainty propagation ranking
│   └── fig5_materials_wave_stress.png       # Transverse wave celerity & elastic yield limits
├── report/
│   └── Vibrations_Project_Report.pdf     # Full 17-page technical report & mathematical derivations
├── src/
│   └── vibrating_wire_analysis.py     # Unified analysis, validation, and 300 DPI plotting script
└── README.md
```

---

## Quick Start

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mohammed-addar/vibrating-wire-tension-modeling.git
   cd vibrating-wire-tension-modeling
   ```

2. **Install dependencies:**
   ```bash
   pip install numpy pandas scipy matplotlib
   ```

3. **Run the analysis and regenerate all figures:**
   ```bash
   python src/vibrating_wire_analysis.py
   ```

---

## Author

**Mohammed Addar**  
B.Sc. Candidate in Mechanical and Energetic Engineering  
Faculty of Sciences of Tétouan — Abdelmalek Essaâdi University (2025–2026)  
[LinkedIn](https://www.linkedin.com/in/mohammed-addar/) • [GitHub](https://github.com/mohammed-addar)
