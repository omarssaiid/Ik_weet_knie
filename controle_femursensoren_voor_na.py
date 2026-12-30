"""IK WEET KNIE - stap 12A: controle op verschuiving van femursensoren.

Gebruik na de volledige stap-11-analyse. Vereist:
    auto_analyse_wallsit_compleet_stap11.py (in dezelfde map)
    Loop experiment/test_*/voor wallsit/*.csv
    Loop experiment/test_*/na wallsit/*.csv
    Loop experiment/test_*/analyse_resultaten/00_tijdvakken_controleren.csv

Er wordt GEEN automatische uitspraak gedaan over welke sensor loszat. Een
veranderde onderlinge montagerotatie kan niet vertellen WELKE van twee
sensoren bewogen is. De extra vergelijkingen zijn alleen bruikbaar als de
houding en de heupzwaaibeweging voor/na vergelijkbaar waren.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

import auto_analyse_wallsit_compleet_stap11 as knie

HOOFDMAP = Path(__file__).resolve().parent / "Loop experiment"
SENSOREN = ("femur_front", "femur_lateraal")


def hoek_deg(a, b, teken_onbelangrijk=False):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if np.linalg.norm(a) < 1e-10 or np.linalg.norm(b) < 1e-10:
        return np.nan
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(np.clip(abs(cos) if teken_onbelangrijk else cos, -1, 1))))


def toestand_per_sensor(gesync, periodes, naam):
    t = gesync["time"]
    s = knie.tijdmasker(t, periodes["stil_begin"])
    h = knie.tijdmasker(t, periodes["sync_begin"])
    if s.sum() < 30:
        raise ValueError(f"{naam}: te weinig stilstandgegevens")
    if h.sum() < 30:
        raise ValueError(f"{naam}: te weinig hip-flexiongegevens")

    g = knie.xyz(gesync["gyro"][naam])
    a = knie.xyz(gesync["acc"][naam])
    bias = g[s].mean(axis=0)
    stil_gyro_rms = float(np.sqrt(np.mean(np.sum((g[s] - bias)**2, axis=1))))
    zwaarte = a[s].mean(axis=0)
    norm = float(np.linalg.norm(zwaarte))
    if norm < 1:
        raise ValueError(f"{naam}: onbruikbare zwaartekrachtmeting")
    zwaarte = zwaarte / norm
    stil_acc_std = float(np.std(np.linalg.norm(a[s], axis=1)))

    # PCA op de 3D-gyroscoopvectoren, met afgetrokken stilstandsbias.
    # De richting en het TEKEN van de eerste as zijn niet anatomisch bepaald.
    v = g[h] - bias
    snelheid = np.linalg.norm(v, axis=1)
    v = v[(snelheid >= 30) & (snelheid <= 600)]
    if len(v) < 30:
        raise ValueError(f"{naam}: onvoldoende hip-flexionpunten voor asvergelijking")
    _, sing, vt = np.linalg.svd(v, full_matrices=False)
    hoofdas = vt[0]
    verklaard = float(sing[0]**2 / np.sum(sing**2))
    return {"zwaarte": zwaarte, "hoofdas": hoofdas,
            "pca_verklaard": verklaard,
            "stil_gyro_rms": stil_gyro_rms, "stil_acc_std": stil_acc_std,
            "punten_hipflexion": len(v)}


def montage_begin_eind(gesync, periodes):
    Q_b, _, _, info_b = knie.bepaal_montagerotatie_femur(gesync, periodes)
    Q_e, info_e = None, None
    if periodes.get("sync_eind") is not None:
        andere = periodes.copy()
        andere["sync_begin"] = periodes["sync_eind"]
        try:
            Q_e, _, _, info_e = knie.bepaal_montagerotatie_femur(gesync, andere)
        except (ValueError, RuntimeError) as exc:
            print("  Eind-hip-flexion: aparte montagefit niet betrouwbaar:", exc)
    hoek_b_e = (float(np.degrees((Q_e * Q_b.inv()).magnitude()))
                if Q_e is not None else np.nan)
    return Q_b, hoek_b_e, info_b, info_e


def analyse_deelnemer(map_deelnemer):
    uitvoer = map_deelnemer / "analyse_resultaten" / "12_sensorcontrole"
    uitvoer.mkdir(parents=True, exist_ok=True)
    vakken = map_deelnemer / "analyse_resultaten" / "00_tijdvakken_controleren.csv"
    if not vakken.exists():
        print(f"OVERGESLAGEN {map_deelnemer.name}: {vakken.name} ontbreekt")
        return

    knie.BASISMAP = map_deelnemer
    knie.UITVOERMAP = uitvoer  # stap-11-grafieken en bestaand CSV niet overschrijven
    knie.TOON_GRAFIEKEN = False
    samenvatting = {}
    montage = {}
    for conditie, mapnaam in knie.CONDITIES.items():
        periodes = knie.lees_bevestigde_tijdvakken(vakken, conditie)
        if any(periodes.get(x) is None for x in ("stil_begin", "sync_begin", "squats")):
            raise ValueError(f"{conditie}: bevestig eerst stil_begin, sync_begin en squats")
        meting, _ = knie.lees_meting(conditie, mapnaam)
        gesync = knie.synchroniseer(conditie, meting, periodes)
        samenvatting[conditie] = {naam: toestand_per_sensor(gesync, periodes, naam)
                                 for naam in SENSOREN}
        montage[conditie] = montage_begin_eind(gesync, periodes)

    Q_voor, d_voor, info_voor, info_e_voor = montage["voor"]
    Q_na, d_na, info_na, info_e_na = montage["na"]
    delta_montage = float(np.degrees((Q_na * Q_voor.inv()).magnitude()))

    rijen = []
    for naam in SENSOREN:
        v, n = samenvatting["voor"][naam], samenvatting["na"][naam]
        rijen.append({
            "sensor": naam,
            "zwaarte_richting_voor_na_deg": hoek_deg(v["zwaarte"], n["zwaarte"]),
            "hipflexion_as_voor_na_deg": hoek_deg(v["hoofdas"], n["hoofdas"], True),
            "hipflexion_as_variantieverklaard_voor_pct": 100 * v["pca_verklaard"],
            "hipflexion_as_variantieverklaard_na_pct": 100 * n["pca_verklaard"],
            "gyro_stil_rms_voor_deg_s": v["stil_gyro_rms"],
            "gyro_stil_rms_na_deg_s": n["stil_gyro_rms"],
            "acc_stil_std_voor_m_s2": v["stil_acc_std"],
            "acc_stil_std_na_m_s2": n["stil_acc_std"],
            "hipflexion_punten_voor": v["punten_hipflexion"],
            "hipflexion_punten_na": n["punten_hipflexion"],
        })
    tabel = pd.DataFrame(rijen)
    tabel.round(3).to_csv(uitvoer / "12_per_sensor_verandering_voor_na.csv", index=False)
    overzicht = pd.DataFrame([{
        "montagerotatie_verschil_voor_na_deg": delta_montage,
        "begin_eind_montageverschil_voor_deg": d_voor,
        "begin_eind_montageverschil_na_deg": d_na,
        "kalibratie_richting_rmse_voor_deg": info_voor["richting_rmse_hipflexion_deg"],
        "kalibratie_richting_rmse_na_deg": info_na["richting_rmse_hipflexion_deg"],
        "eindkalibratie_richting_rmse_voor_deg": (info_e_voor or {}).get("richting_rmse_hipflexion_deg", np.nan),
        "eindkalibratie_richting_rmse_na_deg": (info_e_na or {}).get("richting_rmse_hipflexion_deg", np.nan),
    }])
    overzicht.round(3).to_csv(uitvoer / "12_onderlinge_montage_voor_na.csv", index=False)

    print(f"\n=== {map_deelnemer.name.upper()} – CONTROLE SENSORVERSCHUIVING ===")
    print(f"Verschil onderlinge montage-rotatie VOOR/NA: {delta_montage:.2f}°")
    print(f"Binnen VOOR-opname, montage begin/eind: {d_voor:.2f}°")
    print(f"Binnen NA-opname, montage begin/eind: {d_na:.2f}°")
    print("\nPer sensor in eigen sensorassen (alleen interpreteerbaar bij vergelijkbare houding/beweging):")
    print(tabel[["sensor", "zwaarte_richting_voor_na_deg", "hipflexion_as_voor_na_deg",
                 "hipflexion_as_variantieverklaard_voor_pct",
                 "hipflexion_as_variantieverklaard_na_pct"]].round(2).to_string(index=False))
    print("\nINTERPRETATIE: als bij één sensor duidelijk meer verandert in")
    print("zwaartekrachtrichting en/of bewegingsas terwijl de andere stabiel")
    print("blijft, is die sensor verdachter, maar dit is GEEN sluitend bewijs.")
    print("Let op: een draaiing om de verticaal is voor de zwaartekracht")
    print("onzichtbaar. Verschil in houding of uitvoering kan ook meetellen.")
    print("Bevestig een verschuiving zo mogelijk met video of fysieke markeringen.")

    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    pos = np.arange(len(tabel))
    axs[0].bar(pos, tabel["zwaarte_richting_voor_na_deg"])
    axs[0].set_title("Zwaartekrachtrichting vóór vs. ná")
    axs[0].set_ylabel("Hoekverschil (°)")
    axs[1].bar(pos, tabel["hipflexion_as_voor_na_deg"])
    axs[1].set_title("Hoofdas hip-flexion vóór vs. ná")
    axs[1].set_ylabel("Hoekverschil (°)")
    for a in axs:
        a.set_xticks(pos, ["femur front", "femur lateraal"])
        a.grid(axis="y", alpha=0.25)
    fig.suptitle("Indicaties van mogelijke sensorverschuiving (geen sluitend bewijs)")
    fig.tight_layout()
    fig.savefig(uitvoer / "12_veranderingen_femursensoren.png", dpi=170)
    plt.close(fig)
    print("Bestanden opgeslagen in:", uitvoer)


def main():
    if not HOOFDMAP.is_dir():
        raise FileNotFoundError(f"Map niet gevonden: {HOOFDMAP}")
    mappen = sorted(p for p in HOOFDMAP.glob("test_*") if p.is_dir())
    if not mappen:
        raise FileNotFoundError("Geen test_*-mappen gevonden")
    for map_deelnemer in mappen:
        if any(not (map_deelnemer / sub).is_dir() for sub in knie.CONDITIES.values()):
            continue
        try:
            analyse_deelnemer(map_deelnemer)
        except (ValueError, FileNotFoundError, RuntimeError) as exc:
            print(f"FOUT BIJ {map_deelnemer.name}: {exc}")


if __name__ == "__main__":
    main()
