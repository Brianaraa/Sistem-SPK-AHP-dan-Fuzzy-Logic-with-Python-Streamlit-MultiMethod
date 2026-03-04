import streamlit as st
import pandas as pd
import numpy as np
import skfuzzy as fuzz
import skfuzzy.control as ctrl
import matplotlib.pyplot as plt

def normalize_comparation(M):
    sumCol = M.sum(axis=0)
    return M / sumCol

def weight(M):
    return np.mean(M, axis=1)

def final_weight(W_alt, W_crit):
    return W_alt.T @ W_crit

st.set_page_config(page_title="Tugas 4 - SPK", layout="wide")
page = st.sidebar.selectbox("Pilih Metode", ["AHP", "Fuzzy"])

if page == "AHP":
    st.title("Nara Ganteng - SPK dengan Metode AHP")

    Motor = ["Yamaha", "Honda", "Suzuki", "Kawasaki"]
    Kriteria = ["Gaya", "Keandalan", "Keekonomisan", "Biaya"]

    st.header("Kriteria")
    with st.expander("Detail Perhitungan Kriteria"):
        MPBk = np.array([
            [1, 1/2, 3, 1/2],
            [2, 1, 4, 3],
            [1/3, 1/4, 1, 2],
            [2, 1/3, 1/2, 1],
        ])
        st.subheader("Matriks Perbandingan Berpasangan (Kriteria)")
        st.dataframe(pd.DataFrame(MPBk, index=Kriteria, columns=Kriteria))

        MPBk_norm = normalize_comparation(MPBk)
        st.subheader("Normalisasi Matriks (Kriteria)")
        st.dataframe(pd.DataFrame(MPBk_norm, index=Kriteria, columns=Kriteria))

        Wk = weight(MPBk_norm)
        st.subheader("Eigenvector (Bobot Kriteria)")
        st.dataframe(pd.DataFrame(Wk, index=Kriteria, columns=["Bobot"]))

    weights_alt = {}
    matrices = {
        "Gaya": np.array([[1, 1/2, 2, 1/3],
                          [2, 1, 3, 1/2],
                          [1/2, 1/3, 1, 1/4],
                          [3, 2, 4, 1]]),
        "Keandalan": np.array([[1, 1/2, 3, 2],
                               [2, 1, 4, 3],
                               [1/3, 1/4, 1, 1/2],
                               [1/2, 1/3, 2, 1]]),
        "Keekonomisan": np.array([[1, 60/80, 1, 60/80],
                                  [80/60, 1, 80/60, 1],
                                  [1, 60/80, 1, 60/80],
                                  [80/60, 1, 80/60, 1]]),
        "Biaya": np.array([[1, 16/30, 16/15, 16/40],
                           [30/16, 1, 2, 30/40],
                           [15/16, 1/2, 1, 15/40],
                           [40/16, 40/30, 40/15, 1]])
    }
    for crit, M in matrices.items():
        st.header(f"Alternatif - {crit}")
        with st.expander(f"Detail Perhitungan {crit}"):
            st.subheader("Matriks Berpasangan")
            st.dataframe(pd.DataFrame(M, index=Motor, columns=Motor))
            M_norm = normalize_comparation(M)
            st.subheader("Normalisasi")
            st.dataframe(pd.DataFrame(M_norm, index=Motor, columns=Motor))
            w = weight(M_norm)
            st.subheader("Eigenvector")
            st.dataframe(pd.DataFrame(w, index=Motor, columns=["Bobot"]))
            weights_alt[crit] = w

    w_total = np.vstack([weights_alt[crit] for crit in Kriteria])
    df_weights = pd.DataFrame(w_total.T, index=Motor, columns=Kriteria)
    st.title("Hasil Keputusan AHP")
    st.dataframe(df_weights)

    W_final = final_weight(w_total, Wk)
    df_final = pd.DataFrame(W_final, index=Motor, columns=["Nilai Akhir"]).sort_values(by="Nilai Akhir", ascending=False)
    st.dataframe(df_final)
    best = df_final.index[0]
    best_val = df_final.iloc[0,0]
    st.success(f"Motor terbaik: {best} dengan nilai {best_val:.4f}")

elif page == "Fuzzy":
    st.title("Tugas 4 - SPK dengan Metode Fuzzy")
    suhu_udara_luar = ctrl.Antecedent(np.arange(0, 11, 1), 'suhu_udara_luar')
    suhu_udara_dalam = ctrl.Antecedent(np.arange(0, 11, 1), 'suhu_udara_dalam')
    kelembaban_udara_dalam = ctrl.Antecedent(np.arange(0, 11, 1), 'kelembaban_udara_dalam')

    kipas_angin = ctrl.Consequent(np.arange(0, 26, 1), 'kipas_angin')
    pendingin_udara = ctrl.Consequent(np.arange(0, 26, 1), 'pendingin_udara')
    pemanas = ctrl.Consequent(np.arange(0, 26, 1), 'pemanas')

    suhu_udara_luar['Dingin'] = fuzz.trimf(suhu_udara_luar.universe, [0,0,5])
    suhu_udara_luar['Sejuk'] = fuzz.trapmf(suhu_udara_luar.universe,[0,4,6,10])
    suhu_udara_luar['Hangat'] = fuzz.trimf(suhu_udara_luar.universe,[5,10,10])

    suhu_udara_dalam['Sejuk'] = fuzz.trimf(suhu_udara_dalam.universe,[0,0,5])
    suhu_udara_dalam['Nyaman'] = fuzz.trapmf(suhu_udara_dalam.universe,[0,3,7,10])
    suhu_udara_dalam['Hangat'] = fuzz.trimf(suhu_udara_dalam.universe,[5,10,10])

    kelembaban_udara_dalam['Kering'] = fuzz.trimf(kelembaban_udara_dalam.universe,[0,0,5])
    kelembaban_udara_dalam['Sedang'] = fuzz.trapmf(kelembaban_udara_dalam.universe,[0,4,6,10])
    kelembaban_udara_dalam['Lembab'] = fuzz.trimf(kelembaban_udara_dalam.universe,[5,10,10])

    for systeem in [kipas_angin, pendingin_udara, pemanas]:
        if systeem.label == 'kipas_angin':
            systeem['Lambat'] = fuzz.trimf(systeem.universe,[0,0,12])
            systeem['Sedang'] = fuzz.trimf(systeem.universe,[0,12,25])
            systeem['Cepat'] = fuzz.trimf(systeem.universe,[12,25,25])
        elif systeem.label == 'pendingin_udara':
            systeem['Sedikit'] = fuzz.trimf(systeem.universe,[0,0,12])
            systeem['Sedang'] = fuzz.trimf(systeem.universe,[0,12,25])
            systeem['Banyak'] = fuzz.trimf(systeem.universe,[12,25,25])
        else:
            systeem['Rendah'] = fuzz.trimf(systeem.universe,[0,0,12])
            systeem['Sedang'] = fuzz.trimf(systeem.universe,[0,12,25])
            systeem['Tinggi'] = fuzz.trimf(systeem.universe,[12,25,25])

    rules = [
        ctrl.Rule(suhu_udara_luar['Dingin'] & suhu_udara_dalam['Sejuk'] & kelembaban_udara_dalam['Kering'], [kipas_angin['Lambat'], pendingin_udara['Sedikit'], pemanas['Tinggi']]),
        ctrl.Rule(suhu_udara_luar['Sejuk'] & suhu_udara_dalam['Nyaman'] & kelembaban_udara_dalam['Sedang'], [kipas_angin['Sedang'], pendingin_udara['Sedang'], pemanas['Rendah']]),
        ctrl.Rule(suhu_udara_luar['Hangat'] & suhu_udara_dalam['Hangat'] & kelembaban_udara_dalam['Lembab'], [kipas_angin['Cepat'], pendingin_udara['Sedikit'], pemanas['Rendah']]),
        ctrl.Rule(suhu_udara_luar['Sejuk'] & suhu_udara_dalam['Sejuk'] & kelembaban_udara_dalam['Sedang'], [kipas_angin['Lambat'], pendingin_udara['Banyak'], pemanas['Sedang']]),
        ctrl.Rule(suhu_udara_luar['Hangat'] & suhu_udara_dalam['Nyaman'] & kelembaban_udara_dalam['Sedang'], [kipas_angin['Cepat'], pendingin_udara['Sedang'], pemanas['Rendah']])
    ]

    system_ctrl = ctrl.ControlSystem(rules)
    sim = ctrl.ControlSystemSimulation(system_ctrl)

    st.subheader("Input Nilai")
    ul = st.slider("Udara Luar (0-10)",0.0,10.0,5.0,0.5)
    ud = st.slider("Udara Dalam (0-10)",0.0,10.0,5.0,0.5)
    km = st.slider("kelembaban_udara_dalam (0-10)",0.0,10.0,5.0,0.5)

    sim.input['suhu_udara_luar'] = ul
    sim.input['suhu_udara_dalam'] = ud
    sim.input['kelembaban_udara_dalam'] = km

    sim.compute()

    st.subheader("Hasil Output")
    st.write(f"Kipas Angin: {sim.output['kipas_angin']:.2f}")
    st.write(f"Pendingin Udara: {sim.output['pendingin_udara']:.2f}")
    st.write(f"Pemanas: {sim.output['pemanas']:.2f}")

    def plot_fuzzy_sets(variable, title, input_value):
        fig, ax = plt.subplots()
        for term in variable.terms:
            mf = variable[term].mf
            universe = variable.universe
            ax.plot(universe, mf, label=term)
        ax.axvline(x=input_value,color='black', linestyle='--', label=f"Hasil: {input_value:.2f}")
        ax.set_xlabel(variable.label)
        ax.set_ylabel("Derajat Keanggotaan")
        ax.set_title(title)
        ax.legend()
        st.pyplot(fig)

    with st.expander("Grafik Fungsi Keanggotaan"):
        st.markdown("## Fungsi keanggotaan Input")
        tabs_in = st.tabs(["Suhu Udara Luar", "Suhu Udara Dalam", "kelembaban_udara_dalam"])
        plot_args = [(suhu_udara_luar, "Udara Luar", ul), (suhu_udara_dalam, "Udara Dalam", ud), (kelembaban_udara_dalam, "kelembaban_udara_dalam", km)]
        for tab, args in zip(tabs_in, plot_args):
            with tab:
                plot_fuzzy_sets(*args)
        st.markdown("## Fungsi keanggotaan Output")
        tabs_out = st.tabs(["Kipas Angin", "Pendingin Udara", "Pemanas"])
        plot_args_out = [(kipas_angin, "Kipas Angin", sim.output['kipas_angin']),
                         (pendingin_udara, "Pendingin Udara", sim.output['pendingin_udara']),
                         (pemanas, "Pemanas", sim.output['pemanas'])]
        for tab, args in zip(tabs_out, plot_args_out):
            with tab:
                plot_fuzzy_sets(*args)
