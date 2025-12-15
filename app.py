import json
import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.integrate import solve_ivp


@dataclass
class SolverConfig:
    t_span_rk_end: float
    t_span_full_end: float
    rtol: float
    atol: float
    euler_h: float
    rk4_h: float
    blowup: float
    run_euler: bool
    run_rk4: bool
    run_rk45: bool
    run_radau: bool
    run_bdf: bool
    run_lsoda: bool


def robertson(t: float, y: np.ndarray) -> np.ndarray:
    """Robertson stiff ODE system."""
    y1, y2, y3 = y
    dy1 = -0.04 * y1 + 1.0e4 * y2 * y3
    dy2 = 0.04 * y1 - 1.0e4 * y2 * y3 - 3.0e7 * y2 * y2
    dy3 = 3.0e7 * y2 * y2
    return np.array([dy1, dy2, dy3])


def jac_robertson(t: float, y: np.ndarray) -> np.ndarray:
    """Analytic Jacobian of the Robertson system."""
    y1, y2, y3 = y
    j11 = -0.04
    j12 = 1.0e4 * y3
    j13 = 1.0e4 * y2

    j21 = 0.04
    j22 = -1.0e4 * y3 - 6.0e7 * y2
    j23 = -1.0e4 * y2

    j31 = 0.0
    j32 = 6.0e7 * y2
    j33 = 0.0

    return np.array([[j11, j12, j13], [j21, j22, j23], [j31, j32, j33]])


def euler_explicit(
    f, t0: float, y0: np.ndarray, h: float, t_end: float, blowup: float
) -> Tuple[np.ndarray, np.ndarray, int, str]:
    """Manual explicit Euler integrator with simple blow-up detection."""
    n_steps = int(np.ceil((t_end - t0) / h))
    t_values = [t0]
    y_values = [np.array(y0, dtype=float)]
    status = "OK"

    t = t0
    y = np.array(y0, dtype=float)

    for _ in range(n_steps):
        dydt = f(t, y)
        y = y + h * dydt
        t = t + h

        if not np.all(np.isfinite(y)):
            status = "Gagal: NaN/Inf"
            break

        if np.max(np.abs(y)) > blowup:
            status = f"Gagal: blow-up > {blowup:.1e}"
            break

        t_values.append(t)
        y_values.append(y.copy())

    steps_done = len(t_values) - 1
    return np.array(t_values), np.vstack(y_values).T, steps_done, status


def rk4_fixed(
    f, t0: float, y0: np.ndarray, h: float, t_end: float, blowup: float
) -> Tuple[np.ndarray, np.ndarray, int, str]:
    """Manual fixed-step RK4 integrator with simple blow-up detection."""
    n_steps = int(np.ceil((t_end - t0) / h))
    t_values = [t0]
    y_values = [np.array(y0, dtype=float)]
    status = "OK"

    t = t0
    y = np.array(y0, dtype=float)

    for _ in range(n_steps):
        k1 = f(t, y)
        k2 = f(t + 0.5 * h, y + 0.5 * h * k1)
        k3 = f(t + 0.5 * h, y + 0.5 * h * k2)
        k4 = f(t + h, y + h * k3)
        y = y + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        t = t + h

        if not np.all(np.isfinite(y)):
            status = "Gagal: NaN/Inf"
            break

        if np.max(np.abs(y)) > blowup:
            status = f"Gagal: blow-up > {blowup:.1e}"
            break

        t_values.append(t)
        y_values.append(y.copy())

    steps_done = len(t_values) - 1
    return np.array(t_values), np.vstack(y_values).T, steps_done, status


def _safe_solve_ivp(
    method: str,
    t_span: Tuple[float, float],
    y0: np.ndarray,
    rtol: float,
    atol: float,
    use_jac: bool,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Dict]:
    """Wrapper around solve_ivp with timing and safe error handling."""
    info: Dict = {
        "method": method,
        "interval": f"[{t_span[0]}, {t_span[1]}]",
        "time": np.nan,
        "nfev": np.nan,
        "status": "Tidak dijalankan",
    }

    try:
        t0, tf = t_span
        # log-spaced evaluation (kecuali di t=0)
        if tf <= 0.0:
            t_eval = None
        else:
            t_eval_pos = np.logspace(-6, np.log10(tf), num=400)
            t_eval = np.concatenate(([0.0], t_eval_pos))

        t_start = time.perf_counter()
        if use_jac:
            sol = solve_ivp(
                robertson,
                t_span,
                y0,
                method=method,
                jac=jac_robertson,
                rtol=rtol,
                atol=atol,
                t_eval=t_eval,
            )
        else:
            sol = solve_ivp(
                robertson,
                t_span,
                y0,
                method=method,
                rtol=rtol,
                atol=atol,
                t_eval=t_eval,
            )
        t_end = time.perf_counter()

        info["time"] = t_end - t_start
        info["nfev"] = sol.nfev
        if sol.status == 0:
            info["status"] = "Berhasil"
        else:
            info["status"] = f"Gagal: {sol.message}"

        return sol.t, sol.y, info
    except Exception as exc:  # noqa: BLE001
        info["status"] = f"Error: {exc}"
        return None, None, info


@st.cache_data(show_spinner=False)
def run_simulations(config_dict: Dict) -> Dict:
    """Jalankan semua simulasi berdasarkan konfigurasi input (cache)."""
    cfg = SolverConfig(**config_dict)
    y0 = np.array([1.0, 0.0, 0.0], dtype=float)

    results: Dict[str, Dict] = {}

    # Euler eksplisit
    if cfg.run_euler:
        t0 = 0.0
        t_end = cfg.t_span_rk_end
        t_start = time.perf_counter()
        t_eu, y_eu, steps, status = euler_explicit(
            robertson, t0, y0, cfg.euler_h, t_end, cfg.blowup
        )
        t_finish = time.perf_counter()
        results["Euler"] = {
            "t": t_eu,
            "y": y_eu,
            "time": t_finish - t_start,
            "nfev": steps,
            "status": status,
            "interval": f"[{t0}, {t_end}]",
        }

    # RK4 manual
    if cfg.run_rk4:
        t0 = 0.0
        t_end = cfg.t_span_rk_end
        t_start = time.perf_counter()
        t_rk4, y_rk4, steps, status = rk4_fixed(
            robertson, t0, y0, cfg.rk4_h, t_end, cfg.blowup
        )
        t_finish = time.perf_counter()
        results["RK4"] = {
            "t": t_rk4,
            "y": y_rk4,
            "time": t_finish - t_start,
            "nfev": steps,
            "status": status,
            "interval": f"[{t0}, {t_end}]",
        }

    # RK45 (tanpa Jacobian, interval pendek)
    if cfg.run_rk45:
        t, y, info = _safe_solve_ivp(
            method="RK45",
            t_span=(0.0, cfg.t_span_rk_end),
            y0=y0,
            rtol=cfg.rtol,
            atol=cfg.atol,
            use_jac=False,
        )
        info["t"] = t
        info["y"] = y
        results["RK45"] = info

    # Radau (dengan Jacobian, interval penuh)
    if cfg.run_radau:
        t, y, info = _safe_solve_ivp(
            method="Radau",
            t_span=(0.0, cfg.t_span_full_end),
            y0=y0,
            rtol=cfg.rtol,
            atol=cfg.atol,
            use_jac=True,
        )
        info["t"] = t
        info["y"] = y
        results["Radau"] = info

    # BDF (dengan Jacobian, interval penuh)
    if cfg.run_bdf:
        t, y, info = _safe_solve_ivp(
            method="BDF",
            t_span=(0.0, cfg.t_span_full_end),
            y0=y0,
            rtol=cfg.rtol,
            atol=cfg.atol,
            use_jac=True,
        )
        info["t"] = t
        info["y"] = y
        results["BDF"] = info

    # LSODA (tanpa Jacobian, interval penuh)
    if cfg.run_lsoda:
        t, y, info = _safe_solve_ivp(
            method="LSODA",
            t_span=(0.0, cfg.t_span_full_end),
            y0=y0,
            rtol=cfg.rtol,
            atol=cfg.atol,
            use_jac=False,
        )
        info["t"] = t
        info["y"] = y
        results["LSODA"] = info

    return results


def build_performance_table(results: Dict[str, Dict]) -> pd.DataFrame:
    rows: List[Dict] = []
    for method, res in results.items():
        rows.append(
            {
                "Metode": method,
                "Interval": res.get("interval", ""),
                "Waktu (detik)": float(res.get("time", np.nan)),
                "nfev/steps": float(res.get("nfev", np.nan)),
                "Status": res.get("status", ""),
            }
        )
    if not rows:
        return pd.DataFrame(
            columns=["Metode", "Interval", "Waktu (detik)", "nfev/steps", "Status"]
        )
    return pd.DataFrame(rows)


def render_overview_tab():
    st.markdown(
        """
        ### Ringkasan

        Sistem **Robertson** adalah contoh klasik **stiff ODE** dalam kimia reaksi.
        Pada sistem stiff, ada skala waktu yang **sangat cepat** dan **sangat lambat** sekaligus,
        sehingga metode eksplisit seperti Euler atau RK4 menjadi **tidak stabil** atau **sangat tidak efisien**.

        - **Tujuan simulasi ini**:
          - Menunjukkan bagaimana **Euler** dan **RK4 fixed-step** dapat gagal pada ODE stiff.
          - Membandingkan **RK45** (eksplisit adaptif) dengan solver stiff implisit:
            **Radau**, **BDF**, dan **LSODA**.
          - Melihat **perbandingan kinerja**: waktu komputasi, jumlah evaluasi fungsi (*nfev*), dan status.

        **Catatan:** RK45 hanya diuji pada interval waktu yang lebih pendek untuk
        menghindari waktu komputasi yang sangat besar pada sistem stiff.
        """
    )


def render_model_tab():
    st.markdown("### Model Robertson (Stiff ODE)")

    st.markdown("Sistem ODE:")
    st.latex(
        r"""
        \begin{aligned}
        y_1' &= -0.04\, y_1 + 10^{4} y_2 y_3, \\
        y_2' &= 0.04\, y_1 - 10^{4} y_2 y_3 - 3 \times 10^{7} y_2^{2}, \\
        y_3' &= 3 \times 10^{7} y_2^{2}.
        \end{aligned}
        """
    )

    st.markdown("Kondisi awal:")
    st.latex(r"y_1(0)=1,\quad y_2(0)=0,\quad y_3(0)=0.")

    st.markdown("Konstanta laju yang sangat berbeda skala:")
    st.latex(
        r"""
        k_1 = 0.04,\quad
        k_2 = 10^{4},\quad
        k_3 = 3 \times 10^{7}
        """
    )

    st.markdown(
        """
        Perbedaan skala ini menyebabkan sistem menjadi **stiff**:
        - komponen tertentu berevolusi **sangat cepat**,
        - sementara komponen lain berubah **sangat lambat**.

        Hal ini membuat metode eksplisit membutuhkan **langkah waktu sangat kecil**
        untuk tetap stabil, sehingga **tidak efisien** pada interval waktu panjang.
        """
    )


def render_plots_tab(results: Dict[str, Dict]):
    st.markdown("### Plot Solusi")

    # Euler
    if "Euler" in results and results["Euler"].get("t") is not None:
        st.markdown("#### Bukti kegagalan Euler (jika terjadi)")
        res = results["Euler"]
        t = res["t"]
        y = res["y"]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t, y[0], label="y1", linewidth=2, color="#3799EC")
        ax.plot(t, y[1], label="y2", linewidth=2, color="#48CBFF")
        ax.plot(t, y[2], label="y3", linewidth=2, color="#222245")
        ax.set_xlabel("t", fontsize=11, color="#003172")
        ax.set_ylabel("y", fontsize=11, color="#003172")
        ax.set_title("Euler Eksplisit - symlog", fontsize=12, fontweight="bold", color="#003172")
        ax.set_yscale("symlog", linthresh=1e-8)
        ax.grid(True, which="both", ls="--", alpha=0.3, color="#3799EC")
        ax.legend(fontsize=10)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # RK4
    if "RK4" in results and results["RK4"].get("t") is not None:
        st.markdown("#### Bukti kegagalan RK4 manual (jika terjadi)")
        res = results["RK4"]
        t = res["t"]
        y = res["y"]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t, y[0], label="y1", linewidth=2, color="#3799EC")
        ax.plot(t, y[1], label="y2", linewidth=2, color="#48CBFF")
        ax.plot(t, y[2], label="y3", linewidth=2, color="#222245")
        ax.set_xlabel("t", fontsize=11, color="#003172")
        ax.set_ylabel("y", fontsize=11, color="#003172")
        ax.set_title("RK4 Fixed-step - symlog", fontsize=12, fontweight="bold", color="#003172")
        ax.set_yscale("symlog", linthresh=1e-8)
        ax.grid(True, which="both", ls="--", alpha=0.3, color="#3799EC")
        ax.legend(fontsize=10)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Radau solusi stabil pada interval penuh
    if "Radau" in results and results["Radau"].get("t") is not None:
        st.markdown("#### Solusi stabil (Radau) pada interval penuh (log-log)")
        res = results["Radau"]
        t = res["t"]
        y = res["y"]
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t, y[0], label="y1", linewidth=2, color="#3799EC")
        ax.plot(t, y[1], label="y2", linewidth=2, color="#48CBFF")
        ax.plot(t, y[2], label="y3", linewidth=2, color="#222245")
        ax.set_xlabel("t (log)", fontsize=11, color="#003172")
        ax.set_ylabel("y (log)", fontsize=11, color="#003172")
        ax.set_title("Radau - Log-Log Scale", fontsize=12, fontweight="bold", color="#003172")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", ls="--", alpha=0.3, color="#3799EC")
        ax.legend(fontsize=10)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # Perbandingan y1
    have_any = any(
        m in results and results[m].get("t") is not None
        for m in ("RK45", "Radau", "BDF", "LSODA")
    )
    color_map = {
        "RK45": "#24AFFF",  # Persona 3 Reload 'Yukari Blue'
        "Radau": "#172C62",  # Persona 3 dark blue
        "BDF": "#3799EC",    # Persona 3 main blue
        "LSODA": "#8EEBFF"   # Persona 3 light accent blue
    }
    style_map = {
        "RK45": "-",
        "Radau": "--",
        "BDF": "-.",
        "LSODA": ":",
    }
    if have_any:
        st.markdown("#### Perbandingan y1 (RK45 vs Radau vs BDF vs LSODA)")
        fig, ax = plt.subplots(figsize=(10, 5))
        for method in ("RK45", "Radau", "BDF", "LSODA"):
            if method in results and results[method].get("t") is not None:
                t = results[method]["t"]
                y = results[method]["y"]
                ax.plot(
                    t, y[0],
                    linestyle=style_map.get(method, "-"),
                    label=method,
                    linewidth=2,
                    color=color_map.get(method, "#3799EC"),
                )
        ax.set_xlabel("t (log)", fontsize=11, color="#003172")
        ax.set_ylabel("y1 (log)", fontsize=11, color="#003172")
        ax.set_title("Perbandingan Solver - Log-Log Scale", fontsize=12, fontweight="bold", color="#003172")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(True, which="both", ls="--", alpha=0.3, color="#3799EC")
        ax.legend(fontsize=10)
        plt.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


def render_analysis_tab(results: Dict[str, Dict]):
    st.markdown("### Analisis Otomatis")

    if not results:
        st.info("Jalankan simulasi terlebih dahulu untuk melihat analisis.")
        return

    df = build_performance_table(results)
    st.markdown("#### Tabel kinerja singkat")
    st.dataframe(
        df,
        width="stretch",
        hide_index=True,
    )

    rk45_nfev = results.get("RK45", {}).get("nfev")
    radau_nfev = results.get("Radau", {}).get("nfev")
    bdf_nfev = results.get("BDF", {}).get("nfev")

    bullets = []
    if rk45_nfev and radau_nfev and radau_nfev > 0:
        bullets.append(
            f"- **Rasio nfev RK45 / Radau**: {rk45_nfev / radau_nfev:.1f}"
        )
    if rk45_nfev and bdf_nfev and bdf_nfev > 0:
        bullets.append(f"- **Rasio nfev RK45 / BDF**: {rk45_nfev / bdf_nfev:.1f}")

    st.markdown("#### Narasi")

    narrative_parts = []
    if rk45_nfev and (radau_nfev or bdf_nfev):
        narrative_parts.append(
            "Metode **RK45** sebagai solver eksplisit adaptif cenderung membutuhkan "
            "jumlah evaluasi fungsi (*nfev*) yang **jauh lebih besar** pada sistem stiff "
            "dibandingkan solver implisit seperti **Radau** atau **BDF**."
        )
    if radau_nfev or bdf_nfev:
        narrative_parts.append(
            "Solver **Radau** dan **BDF** memanfaatkan bentuk **implisit** serta informasi "
            "Jacobian sehingga dapat mengambil langkah waktu yang **jauh lebih besar** "
            "namun tetap stabil pada interval panjang."
        )
    narrative_parts.append(
        "Secara konsep, solver implisit menyelesaikan persamaan non-linear di setiap langkah "
        "dengan melibatkan Jacobian, sehingga lebih mahal per langkah tetapi **jauh lebih efisien** "
        "untuk ODE stiff dibandingkan metode eksplisit."
    )
    if "LSODA" in results:
        narrative_parts.append(
            "Metode **LSODA** dapat secara otomatis beralih antara mode non-stiff dan stiff, "
            "memberikan kompromi yang baik tanpa perlu memilih metode secara manual."
        )

    for p in narrative_parts:
        st.markdown(f"- {p}")

    if bullets:
        st.markdown("#### Rasio jumlah evaluasi fungsi (nfev)")
        for b in bullets:
            st.markdown(b)
    else:
        st.markdown(
            "Belum cukup data nfev untuk menghitung rasio. Pastikan RK45, Radau, dan BDF diaktifkan."
        )


def render_export_tab(
    df_perf: pd.DataFrame, config: SolverConfig, results: Dict[str, Dict]
):
    st.markdown("### Export & Reproducibility")

    if df_perf.empty:
        st.info("Tabel kinerja belum tersedia. Jalankan simulasi terlebih dahulu.")
    else:
        csv_perf = df_perf.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download CSV kinerja",
            data=csv_perf,
            file_name="kinerja_solver_robertson.csv",
            mime="text/csv",
            width="stretch",
        )

    config_dict = asdict(config)
    config_json_str = json.dumps(config_dict, indent=2)
    st.download_button(
        label="Download konfigurasi (JSON)",
        data=config_json_str.encode("utf-8"),
        file_name="konfigurasi_simulasi_robertson.json",
        mime="application/json",
        width="stretch",
    )

    st.markdown("#### Konfigurasi terakhir (JSON)")
    st.code(config_json_str, language="json")


def inject_css():
    st.markdown(
        """
        <style>
        /* --- Google Fonts --- */
        @import url('https://fonts.googleapis.com/css2?family=Kanit:wght@700;800&family=Inter:wght@400;500;600&display=swap');

        /* --- CSS Variables (Persona 3 Reload Blue Theme) --- */
        :root {
            --font-heading: 'Kanit', sans-serif;
            --font-body: 'Inter', sans-serif;
            --color-bg-darkest: #071B3A;
            --color-bg-dark: #192547;
            --color-blue-main: #3799EC;
            --color-blue-accent: #24AFFF;
            --color-blue-soft: #48CBFF;
            --color-text: #E2EEFF;
            --color-text-muted: #90AFCF;
            --color-border-glass: rgba(36, 175, 255, 0.19);
            --color-bg-card: rgba(28, 45, 73, 0.88);
            --radius-md: 15px;
            --radius-lg: 22px;
            --color-cyan: #24AFFF;
            --color-darknavy: #172C62;
            --color-blackblue: #222245;
            --color-gradient-persona: linear-gradient(90deg, #24AFFF 0%, #3799EC 60%, #192547 100%);
        }

        html, body, [class*="css"] {
            font-family: var(--font-body) !important;
            color: var(--color-text);
        }

        /* Persona 3 Reload Blue Aurora BG */
        [data-testid="stAppViewContainer"] {
            background:
                linear-gradient(120deg, #071B3A 0%, #3799EC 90%) !important;
            box-shadow: 0 0 120px 0 #24AFFF99 inset;
            background-attachment: fixed;
            background-size: cover;
        }

        /* Headings */
        h1, h2, h3, h4, h5, h6 {
            font-family: var(--font-heading) !important;
            color: #24AFFF !important;
            font-weight: 800 !important;
            letter-spacing: -1.2px;
        }

        /* All Text Elements */
        p, label, .stMarkdown, [data-testid="stExpander"] summary, 
        .stCheckbox label, [data-testid="stSidebar"] label, 
        div[data-baseweb="tab-list"] button, span, div {
            color: var(--color-text) !important;
        }

        /* --- Sidebar --- */
        [data-testid="stSidebar"] {
            background: rgba(20, 34, 64, 0.85);
            backdrop-filter: blur(10px);
            border-right: 1.5px solid var(--color-border-glass);
        }

        /* --- Main Content & Header --- */
        [data-testid="stHeader"] {
            background-color: transparent;
            box-shadow: none;
        }

        .main .block-container {
            padding-top: 2rem;
            padding-bottom: 2.7rem;
        }

        /* --- Card Component (Persona Glassmorphism) --- */
        .card {
            background: var(--color-bg-card);
            backdrop-filter: blur(12px);
            border-radius: var(--radius-lg);
            padding: 1.4rem 1.9rem;
            margin-bottom: 1.4rem;
            border: 1.2px solid var(--color-border-glass);
            box-shadow: 0 7px 33px 0 #1925474d;
        }

        /* --- Buttons --- */
        .stButton > button {
            font-family: var(--font-heading);
            font-weight: 700;
            border-radius: var(--radius-md);
            padding: 0.7rem 1.4rem;
            border: none;
            transition: all 0.3s;
            background: var(--color-gradient-persona);
            color: #FFF;
            box-shadow: 0 3px 18px #24AFFF44;
        }
        .stButton > button[kind="secondary"], .stButton > button:not([kind]){
            background: var(--color-bg-card);
            color: var(--color-blue-main);
            border: 1.2px solid var(--color-blue-accent);
        }
        .stButton > button:active {
            filter: brightness(0.95);
        }
        .stButton > button:hover {
            transform: translateY(-2px) scale(1.02);
            box-shadow: 0 8px 32px #24AFFF77;
        }

        /* --- Download Button --- */
        [data-testid="stDownloadButton"] > button {
            background: var(--color-gradient-persona) !important;
            backdrop-filter: blur(6px) !important;
            color: #FFF !important;
            border: 1.2px solid var(--color-blue-accent) !important;
            border-radius: var(--radius-md) !important;
            width: 100% !important;
        }
        [data-testid="stDownloadButton"] > button:hover {
            background: linear-gradient(120deg, #3799EC 30%, #24AFFF 100%) !important;
            border-color: #3799EC !important;
        }

        /* Inputs */
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input,
        [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        [data-testid="stTextArea"] textarea {
            background: rgba(36, 71, 112, 0.10) !important;
            border: 1.2px solid var(--color-blue-accent) !important;
            color: var(--color-text) !important;
            border-radius: var(--radius-md) !important;
        }
        [data-testid="stNumberInput"] input::placeholder,
        [data-testid="stTextInput"] input::placeholder,
        [data-testid="stTextArea"] textarea::placeholder {
            color: var(--color-text-muted) !important;
            opacity: 0.7;
        }
        [data-testid="stSelectbox"] div[data-baseweb="select"] span {
            color: var(--color-blue-accent) !important;
        }

        /* --- Dataframe / Table --- */
        [data-testid="stDataFrame"] {
            border-radius: var(--radius-lg);
            overflow: hidden;
            background: #071B3A !important;
        }

        [data-testid="stDataFrame"] thead {
            background: #192547 !important;
        }

        [data-testid="stDataFrame"] thead th {
            font-family: var(--font-heading);
            font-weight: 600;
            color: #24AFFF !important;
            border-bottom: 2px solid #3799EC !important;
        }

        [data-testid="stDataFrame"] tbody td {
            color: var(--color-text) !important;
            border-color: var(--color-border-glass) !important;
        }

        /* --- Tab Styling (PARTY! with Persona 3 blue) --- */
        div[data-baseweb="tab-list"] button {
            font-family: var(--font-heading);
            font-weight: 700;
            color: var(--color-text-muted);
            background: transparent;
            border-radius: 12px 12px 0 0;
            padding: 0.52rem 1.2rem;
            border: 0;
        }
        div[data-baseweb="tab-list"] button[aria-selected="true"] {
            color: #24AFFF !important;
            background: rgba(55, 153, 236, 0.11);
            border-bottom: 3px solid #24AFFF;
            font-weight: 800;
        }

        /* --- Metric Component --- */
        [data-testid="stMetric"] {
            background: var(--color-bg-card);
            backdrop-filter: blur(8px);
            border: 1.2px solid var(--color-blue-main);
            border-radius: var(--radius-md);
            padding: 1rem;
        }
        [data-testid="stMetric"] label,
        [data-testid="stMetric"] div {
            color: var(--color-blue-accent) !important;
        }

        /* --- Info Box (Blue) --- */
        [data-testid="stInfo"] {
            background: rgba(55,153,236,0.13);
            border: 1.2px solid rgba(55,153,236,0.46);
            border-radius: var(--radius-md);
        }
        [data-testid="stInfo"] * {
            color: var(--color-blue-main) !important;
        }

        /* --- Expander --- */
        [data-testid="stExpander"] {
            background: var(--color-bg-card);
            border: 1.2px solid var(--color-blue-main);
            border-radius: var(--radius-md);
        }

        /* --- Checkbox & Radio --- */
        .stCheckbox {
            padding: 0.24rem 0;
        }

        /* --- Code Block (Blue highlights) --- */
        [data-testid="stCodeBlock"] {
            background: #071B3A !important;
            color: #24AFFF !important;
            border: 1.2px solid #3799EC !important;
            border-radius: var(--radius-md) !important;
        }
        [data-testid="stCodeBlock"] * {
            color: #48CBFF !important;
        }

        /* --- Mobile Responsiveness --- */
        @media (max-width: 768px) {
            .stButton > button {
                width: 100%;
            }
            .card {
                padding: 1rem .7rem;
                margin-bottom: 1rem;
            }
            h1 {
                font-size: 1.7rem !important;
            }
            [data-testid="stMetric"] {
                padding: 0.7rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="TA-11 Stiff ODE Simulator (Robertson Reaction)",
        layout="wide",
    )
    inject_css()

    st.sidebar.title("Pengaturan")

    st.sidebar.markdown("#### Pilihan kasus")
    case = st.sidebar.selectbox(
        "Kasus reaksi",
        options=["Robertson (stiff)"],
        index=0,
        help="Untuk tugas ini hanya kasus Robertson yang digunakan.",
    )

    st.sidebar.markdown(
        "Simulasi ODE stiff Robertson untuk membandingkan metode eksplisit "
        "dan solver stiff implisit."
    )

    with st.sidebar.expander("🔬 Pengaturan Simulasi", expanded=True):
        t_span_rk_end = st.number_input(
            "Akhir waktu (Non-Stiff Solvers)",
            min_value=1e-3,
            max_value=1e5,
            value=1e2,
            step=1.0,
            format="%.0f",
            help="Interval untuk Euler, RK4, dan RK45. Dibuat lebih pendek untuk stabilitas.",
        )
        t_span_full_end = st.number_input(
            "Akhir waktu (Stiff Solvers)",
            min_value=1.0,
            max_value=1e7,
            value=1e5,
            step=10.0,
            format="%.0f",
            help="Interval untuk Radau, BDF, dan LSODA."
        )
        
        st.markdown("**Toleransi**")
        col_tol1, col_tol2 = st.columns(2)
        rtol = col_tol1.number_input("rtol", min_value=1e-12, max_value=1e-1, value=1e-6, format="%.1e")
        atol = col_tol2.number_input("atol", min_value=1e-14, max_value=1e-6, value=1e-10, format="%.1e")
        
        st.markdown("**Parameter Lain**")
        col_param1, col_param2 = st.columns(2)
        euler_h = col_param1.number_input("Langkah Euler (h)", min_value=1e-5, max_value=1.0, value=1e-2, format="%.1e")
        rk4_h = col_param2.number_input("Langkah RK4 (h)", min_value=1e-5, max_value=1.0, value=1e-2, format="%.1e")
        blowup = st.number_input("Batas blow-up", min_value=1e2, max_value=1e12, value=1e6, format="%.1e")

    with st.sidebar.expander("⚙️ Pilihan Metode Solver", expanded=True):
        run_euler = st.checkbox("Run Euler", value=True)
        run_rk4 = st.checkbox("Run RK4 manual", value=True)
        run_rk45 = st.checkbox("Run RK45", value=True)
        st.markdown("---_Stiff Solvers_---")
        run_radau = st.checkbox("Run Radau", value=True)
        run_bdf = st.checkbox("Run BDF", value=True)
        run_lsoda = st.checkbox("Run LSODA", value=True)

    st.sidebar.info(
        "RK45 bisa sangat mahal pada interval panjang. Disarankan menguji pada interval pendek (misal, t < 1000)."
    )

    col_btn1, col_btn2 = st.sidebar.columns(2)
    with col_btn1:
        run_clicked = st.button("Run Simulation", type="primary", width="stretch")
    with col_btn2:
        reset_clicked = st.button("Reset defaults", width="stretch")

    if reset_clicked:
        st.rerun()

    # --- Hero Header ---
    st.markdown(
        """
        <div style="text-align: left; margin-bottom: 2rem;">
            <h1 style="font-size: 2.8rem; font-weight: 850; background: linear-gradient(90deg, #24AFFF 10%, #3799EC 55%, #222245 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;">Stiff ODE Simulator</h1>
            <p style="font-size: 1.13rem; color: #E2EEFF; margin-top: 0.45rem;">Menganalisis & membandingkan kinerja solver pada persamaan diferensial kaku (stiff).</p>
            <span style="font-size: 0.79rem; background-color: rgba(55, 153, 236, 0.20); color: #24AFFF; padding: 6px 12px; border-radius: 12px; font-weight: 600; border: 1.3px solid #24AFFF55; display: inline-block; margin-top: 0.5rem;">Stiff ODE • Robertson Problem</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    config = SolverConfig(
        t_span_rk_end=float(t_span_rk_end),
        t_span_full_end=float(t_span_full_end),
        rtol=float(rtol),
        atol=float(atol),
        euler_h=float(euler_h),
        rk4_h=float(rk4_h),
        blowup=float(blowup),
        run_euler=bool(run_euler),
        run_rk4=bool(run_rk4),
        run_rk45=bool(run_rk45),
        run_radau=bool(run_radau),
        run_bdf=bool(run_bdf),
        run_lsoda=bool(run_lsoda),
    )

    if "latest_results" not in st.session_state:
        st.session_state["latest_results"] = {}
    if "latest_config" not in st.session_state:
        st.session_state["latest_config"] = config

    if run_clicked:
        with st.spinner("Running simulations..."):
            results = run_simulations(asdict(config))
        st.session_state["latest_results"] = results
        st.session_state["latest_config"] = config
        st.success("Simulasi selesai.")

    results = st.session_state.get("latest_results", {})
    latest_config: SolverConfig = st.session_state.get("latest_config", config)

    df_perf = build_performance_table(results)

    # --- Metrics Row (hanya tampil jika ada hasil) ---
    if not df_perf.empty:
        successful_runs = df_perf[df_perf["Status"] == "Berhasil"]
        if not successful_runs.empty:
            total_runtime = successful_runs["Waktu (detik)"].sum()
            fastest_method = successful_runs.loc[successful_runs["Waktu (detik)"].idxmin()]
            rk45_nfev = results.get("RK45", {}).get("nfev", "N/A")
            bdf_nfev = results.get("BDF", {}).get("nfev", "N/A")

            st.markdown("<div style='margin-bottom: 2rem;'>", unsafe_allow_html=True)
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.metric("⏱️ Total Runtime", f"{total_runtime:.3f} s")
                st.markdown("</div>", unsafe_allow_html=True)
            with col2:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.metric("⚡ Metode Tercepat", fastest_method["Metode"], f"{fastest_method['Waktu (detik)']:.3f} s")
                st.markdown("</div>", unsafe_allow_html=True)
            with col3:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.metric("⚙️ RK45 nfev", f"{rk45_nfev}")
                st.markdown("</div>", unsafe_allow_html=True)
            with col4:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.metric("🔧 BDF nfev", f"{bdf_nfev}")
                st.markdown("</div>", unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)

    # --- Main Content in Tabs ---
    tabs = st.tabs(["Overview", "Model", "Results", "Plots", "Analysis", "Export"])

    with tabs[0]:
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            render_overview_tab()
            st.markdown("</div>", unsafe_allow_html=True)
    with tabs[1]:
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            render_model_tab()
            st.markdown("</div>", unsafe_allow_html=True)

    with tabs[2]:
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown("### Hasil & Kinerja Solver")
            if df_perf.empty:
                st.info("Belum ada hasil. Silakan jalankan simulasi.")
            else:
                st.dataframe(
                    df_perf,
                    use_container_width=True,
                    hide_index=True,
                )
                st.markdown(
                    "<p style='font-size: 0.9rem; color: #90AFCF;'>Tabel di atas merangkum waktu komputasi, jumlah evaluasi fungsi (nfev/steps), dan status masing-masing metode.</p>",
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

    with tabs[3]:
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            render_plots_tab(results)
            st.markdown("</div>", unsafe_allow_html=True)

    with tabs[4]:
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            render_analysis_tab(results)
            st.markdown("</div>", unsafe_allow_html=True)

    with tabs[5]:
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            render_export_tab(df_perf, latest_config, results)
            st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()


