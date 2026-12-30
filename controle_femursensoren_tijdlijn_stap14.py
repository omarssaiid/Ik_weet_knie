"""IK WEET KNIE – stap 14: tijdsafhankelijke controle van twee femursensoren.

Doel: onderzoeken *wanneer* femur_front en femur_lateraal uiteen gaan lopen.
Nadrukkelijk NIET: vaststellen welke sensor fysiek is verschoven, of
varus-/valgushoek van de knie berekenen.

Leg dit bestand NAAST auto_analyse_wallsit_compleet_stap11.py in 'Ik weet knie'.
De twee bestaande metingen, inclusief bevestigde tijdvakken in
Loop experiment/test_*/analyse_resultaten/00_tijdvakken_controleren.csv,
worden gelezen, NIET gewijzigd. Nieuwe output in submap
analyse_resultaten/14_tijdsafhankelijke_sensorcontrole/.

Benodigd: numpy, pandas, matplotlib, scipy (dezelfde als stap 11).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

import auto_analyse_wallsit_compleet_stap11 as knie

HOOFDMAP = Path(__file__).resolve().parent / "Loop experiment"
FASEN = ("sync_begin", "squats", "landingen", "sync_eind")
FASEN_NAMEN = {
    "sync_begin": "Hip-flexion begin",
    "squats": "Squats",
    "landingen": "Landingen",
    "sync_eind": "Hip-flexion eind",
}
VENSTER_SEC = 2.0
STAP_SEC = 0.5
MIN_GELDIGE_PUNTEN = 20


def monsters_sensorverschil(gesync, periodes):
    """Bias-gecorrigeerde femur-gyrovectoren in dezelfde sensorassen.

    ÉÉN montage-uitlijning wordt geschat met de eerste hip-flexion en
    daarna BEVRoren. Zo kan een latere afwijking zichtbaar worden.
    We sluiten heel lage snelheden en forse impacts uit van hoekvergelijking.
    """
    Q, gf, gl, info = knie.bepaal_montagerotatie_femur(gesync, periodes)
    t = np.asarray(gesync["time"], dtype=float)
    gl_aligned = Q.apply(gl)
    sf = np.linalg.norm(gf, axis=1)
    sl = np.linalg.norm(gl, axis=1)
    ratio = sf / np.maximum(sl, 1e-8)
    actief = (sf >= 30) & (sl >= 30) & (sf < 600) & (sl < 600)
    geldig = actief & (ratio >= 0.5) & (ratio <= 2.0)

    # Het absolute verschil wordt ten opzichte van de gemiddelde magnitude
    # genormaliseerd; rotatie van de sensor verandert deze grootheid idealiter niet.
    richtingshoek = np.full(len(t), np.nan)
    mag_verschil_pct = np.full(len(t), np.nan)
    mag_getekend_pct = np.full(len(t), np.nan)
    if np.any(geldig):
        c = np.einsum("ij,ij->i", gf[geldig], gl_aligned[geldig]) / (sf[geldig] * sl[geldig])
        richtingshoek[geldig] = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
        teken = 200.0 * (sf[geldig] - sl[geldig]) / (sf[geldig] + sl[geldig])
        mag_getekend_pct[geldig] = teken
        mag_verschil_pct[geldig] = np.abs(teken)

    df = pd.DataFrame({
        "imu_tijd_s": t,
        "gyro_front_grootte_deg_s": sf,
        "gyro_lateraal_grootte_deg_s": sl,
        "beide_actief": actief,
        "bruikbaar_richting": geldig,
        "richtingsverschil_deg": richtingshoek,
        "verschil_gyro_grootte_pct": mag_verschil_pct,
        "getekend_verschil_grootte_pct": mag_getekend_pct,
    })
    return df, info


def statistiek(df, begin, einde):
    masker = (df["imu_tijd_s"].to_numpy() >= begin) & (df["imu_tijd_s"].to_numpy() <= einde)
    sub = df.loc[masker]
    act = int(sub["beide_actief"].sum())
    valid = sub.loc[sub["bruikbaar_richting"]]
    n = len(valid)
    result = {
        "begin_s": round(float(begin), 3), "einde_s": round(float(einde), 3),
        "actieve_punten": act, "bruikbare_punten": n,
        "dekking_van_actief_pct": round(100 * n / act, 1) if act else np.nan,
        "richting_mediaan_deg": np.nan, "richting_p90_deg": np.nan,
        "grootteverschil_mediaan_pct": np.nan,
        "front_grootte_mediaan_deg_s": np.nan,
        "lateraal_grootte_mediaan_deg_s": np.nan,
    }
    if n >= MIN_GELDIGE_PUNTEN:
        result.update({
            "richting_mediaan_deg": float(valid["richtingsverschil_deg"].median()),
            "richting_p90_deg": float(valid["richtingsverschil_deg"].quantile(.90)),
            "grootteverschil_mediaan_pct": float(valid["verschil_gyro_grootte_pct"].median()),
            "front_grootte_mediaan_deg_s": float(valid["gyro_front_grootte_deg_s"].median()),
            "lateraal_grootte_mediaan_deg_s": float(valid["gyro_lateraal_grootte_deg_s"].median()),
        })
    return result


def maak_rollende_vensters(df, fasen):
    rijen = []
    tmin, tmax = float(df["imu_tijd_s"].iloc[0]), float(df["imu_tijd_s"].iloc[-1])
    # Inclusief rust; rust heeft vrijwel geen bruikbare gyro-richtingspunten.
    centra = np.arange(tmin + VENSTER_SEC/2, tmax - VENSTER_SEC/2 + 1e-7, STAP_SEC)
    for midden in centra:
        rij = statistiek(df, midden - VENSTER_SEC/2, midden + VENSTER_SEC/2)
        rij["centrum_s"] = round(float(midden), 3)
        hits = [f for f in FASEN if fasen.get(f) and fasen[f][0] <= midden <= fasen[f][1]]
        rij["fase"] = hits[0] if hits else "overgang/rust"
        rijen.append(rij)
    return pd.DataFrame(rijen)


def zoek_herhalingen(df, gesync, periodes, conditie, map_resultaten):
    rijen = []
    periode = periodes.get("squats")
    if periode is not None:
        pad = map_resultaten / f"{conditie}_08_squat_tijdvakken.csv"
        if pad.exists():
            try:
                bron = pd.read_csv(pad)
                if {"squat", "begin_s", "einde_s"}.issubset(bron.columns):
                    for _, r in bron.iterrows():
                        b, e = float(r["begin_s"]), float(r["einde_s"])
                        if not (periode[0] - .2 <= b < e <= periode[1] + .2):
                            continue
                        rijen.append({"activiteit": "squat", "nummer": int(r["squat"]),
                                     **statistiek(df, b, e)})
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"WAARSCHUWING: squattijdvakken overgeslagen: {exc}")

    landing = periodes.get("landingen")
    landing_tijden = []
    if landing is not None:
        t = np.asarray(gesync["time"])
        m = knie.tijdmasker(t, landing)
        g = knie.grootte(gesync["gyro"]["femur_lateraal"])[m]
        if len(g) > 20:
            indices, _ = find_peaks(g, height=400, prominence=300,
                                    distance=max(1, int(4 * knie.INTERPOLATIE_HZ)))
            landing_tijden = [float(x) for x in t[m][indices]]
            for i, p in enumerate(landing_tijden, 1):
                b, e = max(float(landing[0]), p - 1.0), min(float(landing[1]), p + 1.0)
                rijen.append({"activiteit": "landing_kandidaat", "nummer": i,
                             "piek_s": round(p, 3), **statistiek(df, b, e)})
    return pd.DataFrame(rijen), landing_tijden


def video_kolom(tijd, periodes):
    """Alleen voorlopige koppeling indien beide stompankers bevestigd zijn."""
    if periodes.get("stomp_imu") is None or periodes.get("stomp_video") is None:
        return np.nan
    return tijd + float(periodes["stomp_video"]) - float(periodes["stomp_imu"])


def figuur_tijdlijn(conditie, df, rollend, fasen, landingen, uitvoer):
    fig, assen = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
    x = rollend["centrum_s"]
    assen[0].plot(x, rollend["richting_mediaan_deg"], label="Richtingsverschil femursensoren")
    assen[0].set_ylabel("Gyro-richtingsverschil (°)")
    assen[0].legend(loc="upper right")
    assen[1].plot(x, rollend["grootteverschil_mediaan_pct"],
                  label="Absoluut verschil gyro-grootte")
    assen[1].set_ylabel("Verschil grootte (%)")
    assen[1].legend(loc="upper right")
    assen[2].plot(df["imu_tijd_s"], df["gyro_front_grootte_deg_s"], label="Femur front", alpha=.8, lw=.8)
    assen[2].plot(df["imu_tijd_s"], df["gyro_lateraal_grootte_deg_s"],
                  label="Femur lateraal", alpha=.8, lw=.8)
    assen[2].set_ylabel("Gyroscoopgrootte (°/s)")
    assen[2].set_xlabel("IMU-tijd (s), referentie femur front")
    assen[2].legend(loc="upper right")
    for a in assen:
        for fase in FASEN:
            periode = fasen.get(fase)
            if periode is not None:
                a.axvspan(periode[0], periode[1], alpha=.06)
                a.axvline(periode[0], linestyle=":", linewidth=.8, alpha=.5)
        for xland in landingen:
            a.axvline(xland, linestyle="--", color="gray", alpha=.4, lw=.8)
        a.grid(alpha=.22)
    ypos = assen[0].get_ylim()[1] * .92
    for fase in FASEN:
        periode = fasen.get(fase)
        if periode is not None:
            assen[0].text(sum(periode)/2, ypos, FASEN_NAMEN[fase],
                          fontsize=8, ha="center", va="top")
    fig.suptitle(f"{conditie.upper()} – tijdsafhankelijke sensorovereenkomst (geen kniehoek)")
    fig.tight_layout()
    fig.savefig(uitvoer / f"{conditie}_14_sensorcontrole_tijdlijn.png", dpi=170)
    plt.close(fig)


def analyse_deelnemer(map_deelnemer):
    resultatenmap = map_deelnemer / "analyse_resultaten"
    vakken = resultatenmap / "00_tijdvakken_controleren.csv"
    if not vakken.is_file():
        print(f"OVERSLAAN: {map_deelnemer.name} mist {vakken.name}")
        return
    uitvoer = resultatenmap / "14_tijdsafhankelijke_sensorcontrole"
    uitvoer.mkdir(parents=True, exist_ok=True)
    knie.BASISMAP = map_deelnemer
    knie.UITVOERMAP = uitvoer   # eventuele synchronisatiegrafieken alleen in deze submap
    knie.TOON_GRAFIEKEN = False
    samenvattingen = []
    for conditie, mapnaam in knie.CONDITIES.items():
        periodes = knie.lees_bevestigde_tijdvakken(vakken, conditie)
        vereist = ("stil_begin", "sync_begin", "squats", "landingen", "sync_eind")
        missen = [p for p in vereist if periodes.get(p) is None]
        if missen:
            print(f"{map_deelnemer.name}/{conditie}: ontbrekende bevestigde fasen: {', '.join(missen)}")
            continue
        meting, _ = knie.lees_meting(conditie, mapnaam)
        gesync = knie.synchroniseer(conditie, meting, periodes)
        df, info = monsters_sensorverschil(gesync, periodes)
        df["videotijd_s_voorlopig"] = video_kolom(df["imu_tijd_s"], periodes)
        df.to_csv(uitvoer / f"{conditie}_14_per_meetpunt.csv", index=False, float_format="%.4f")

        samenvatting = []
        for fase in FASEN:
            rij = {"conditie": conditie, "fase": fase,
                   **statistiek(df, *periodes[fase])}
            samenvatting.append(rij)
            samenvattingen.append(rij)
        pd.DataFrame(samenvatting).to_csv(uitvoer / f"{conditie}_14_fasen.csv", index=False)
        rollend = maak_rollende_vensters(df, periodes)
        rollend["videotijd_s_voorlopig"] = video_kolom(rollend["centrum_s"], periodes)
        rollend.to_csv(uitvoer / f"{conditie}_14_vensters_2s.csv", index=False)
        herhalingen, landingspieken = zoek_herhalingen(df, gesync, periodes,
                                                      conditie, resultatenmap)
        if not herhalingen.empty:
            herhalingen["video_begin_s_voorlopig"] = video_kolom(
                herhalingen["begin_s"], periodes)
            herhalingen["video_eind_s_voorlopig"] = video_kolom(
                herhalingen["einde_s"], periodes)
            if "piek_s" in herhalingen.columns:
                herhalingen["video_piek_s_voorlopig"] = video_kolom(
                    herhalingen["piek_s"], periodes)
            herhalingen.to_csv(uitvoer / f"{conditie}_14_herhalingen.csv", index=False)
        figuur_tijdlijn(conditie, df, rollend, periodes, landingspieken, uitvoer)

        print(f"\n=== {map_deelnemer.name.upper()} / {conditie.upper()} – TIJDSAFHANKELIJKE FEMURCONTROLE ===")
        print(f"Montage geschat uit eerste hip-flexion; "
              f"richting-RMSE tijdens kalibratie: {info['richting_rmse_hipflexion_deg']:.2f}°")
        columns = ["fase", "bruikbare_punten", "richting_mediaan_deg",
                   "grootteverschil_mediaan_pct"]
        print(pd.DataFrame(samenvatting)[columns].round(2).to_string(index=False))
        print(f"Aantal landingspieken: {len(landingspieken)}; IMU-tijden: "
              f"{np.round(landingspieken, 2).tolist()}")
        print("LET OP: verschillen tussen verschillende activiteiten bewijzen GEEN montageverschuiving.")

    if samenvattingen:
        pd.DataFrame(samenvattingen).to_csv(uitvoer / "14_vergelijking_fasen_voor_na.csv", index=False)
        print(f"\nBestanden opgeslagen in: {uitvoer}")
        print("LET OP: de test kan niet bepalen welke sensor verschoof; video/foto blijft nodig.")


def main():
    if not HOOFDMAP.is_dir():
        raise FileNotFoundError(f"Map niet gevonden: {HOOFDMAP}")
    mappen = sorted(p for p in HOOFDMAP.glob("test_*") if p.is_dir())
    if not mappen:
        raise FileNotFoundError(f"Geen test_*-mappen onder {HOOFDMAP}")
    for pad in mappen:
        if not all((pad / p).is_dir() for p in knie.CONDITIES.values()):
            continue
        try:
            analyse_deelnemer(pad)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"FOUT BIJ {pad.name}: {exc}")


if __name__ == "__main__":
    main()
