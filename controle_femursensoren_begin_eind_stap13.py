"""IK WEET KNIE - stap 13: gerichte controle op sensormontageverschuiving.

Vereist naast dit bestand:
  auto_analyse_wallsit_compleet_stap11.py
  Loop experiment/test_*/voor wallsit/*.csv
  Loop experiment/test_*/na wallsit/*.csv
  Loop experiment/test_*/analyse_resultaten/00_tijdvakken_controleren.csv

Uitkomsten zijn aanwijzingen, geen bewijs welke sensor fysiek bewoog.
Een gewijzigde houding of hip-flexion-uitvoering kan vergelijkbare verschillen
geven; zwaartekracht alleen detecteert geen rotatie rond de verticale as.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import auto_analyse_wallsit_compleet_stap11 as knie

HOOFDMAP = Path(__file__).resolve().parent / "Loop experiment"
FEMUR = ("femur_front", "femur_lateraal")


def vectorhoek_deg(a, b, teken_onbelangrijk=False):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if np.linalg.norm(a) < 1e-8 or np.linalg.norm(b) < 1e-8:
        return np.nan
    cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    if teken_onbelangrijk:
        cos = abs(cos)
    return float(np.degrees(np.arccos(np.clip(cos, -1, 1))))


def statisch_interval(gesync, naam, periode):
    masker = knie.tijdmasker(gesync["time"], periode)
    if masker.sum() < 30:
        raise ValueError(f"{naam}: te weinig stilstandmonsters voor {periode}")
    g = knie.xyz(gesync["gyro"][naam])[masker]
    a = knie.xyz(gesync["acc"][naam])[masker]
    bias = np.mean(g, axis=0)
    zwaarte = np.mean(a, axis=0)
    return {
        "bias": bias,
        "zwaarte": zwaarte / np.linalg.norm(zwaarte),
        "gyro_rms": float(np.sqrt(np.mean(np.sum((g-bias)**2, axis=1)))),
        "acc_std": float(np.std(np.linalg.norm(a, axis=1)))
    }


def hipflexion_as(gesync, naam, periode, bias):
    mask = knie.tijdmasker(gesync["time"], periode)
    g = knie.xyz(gesync["gyro"][naam])[mask] - bias
    snelheid = np.linalg.norm(g, axis=1)
    g = g[(snelheid > 30) & (snelheid < 600)]
    if len(g) < 30:
        raise ValueError(f"{naam}: te weinig hip-flexionmonsters in {periode}")
    _, s, vt = np.linalg.svd(g, full_matrices=False)
    return vt[0], float(s[0]**2 / np.sum(s**2)), float(s[1]**2 / np.sum(s**2)), len(g)


def fit_montage(gesync, vakken, gebruik_einde):
    config = vakken.copy()
    if gebruik_einde:
        config["stil_begin"] = vakken["stil_eind"]
        config["sync_begin"] = vakken["sync_eind"]
    q, _, _, info = knie.bepaal_montagerotatie_femur(gesync, config)
    return q, info


def controle_deelnemer(map_deelnemer):
    vakkenpad = map_deelnemer / "analyse_resultaten" / "00_tijdvakken_controleren.csv"
    if not vakkenpad.exists():
        print(f"OVERGESLAGEN {map_deelnemer.name}: {vakkenpad} ontbreekt")
        return
    uitvoer = map_deelnemer / "analyse_resultaten" / "13_sensorverschuiving_check"
    uitvoer.mkdir(parents=True, exist_ok=True)
    knie.BASISMAP = map_deelnemer
    knie.UITVOERMAP = uitvoer
    knie.TOON_GRAFIEKEN = False
    samenvatting = []
    montage = []
    details = []
    for conditie, mapnaam in knie.CONDITIES.items():
        perioden = knie.lees_bevestigde_tijdvakken(vakkenpad, conditie)
        vereist = ("stil_begin", "stil_eind", "sync_begin", "sync_eind")
        ontbreken = [naam for naam in vereist if perioden.get(naam) is None]
        if ontbreken:
            print(f"{conditie.upper()}: geen bevestigde periodes: {', '.join(ontbreken)}")
            continue
        meting, _ = knie.lees_meting(conditie, mapnaam)
        gesync = knie.synchroniseer(conditie, meting, perioden)
        for naam in FEMUR:
            begin_stil = statisch_interval(gesync, naam, perioden["stil_begin"])
            eind_stil = statisch_interval(gesync, naam, perioden["stil_eind"])
            as_begin, p1, p2, n1 = hipflexion_as(
                gesync, naam, perioden["sync_begin"], begin_stil["bias"]
            )
            as_eind, q1, q2, n2 = hipflexion_as(
                gesync, naam, perioden["sync_eind"], eind_stil["bias"]
            )
            details.append({
                "conditie": conditie, "sensor": naam,
                "zwaarte_begin_eind_deg": vectorhoek_deg(begin_stil["zwaarte"], eind_stil["zwaarte"]),
                "hipflexion_as_begin_eind_deg": vectorhoek_deg(as_begin, as_eind, True),
                "gyro_rms_begin_deg_s": begin_stil["gyro_rms"],
                "gyro_rms_eind_deg_s": eind_stil["gyro_rms"],
                "acc_std_begin_m_s2": begin_stil["acc_std"],
                "acc_std_eind_m_s2": eind_stil["acc_std"],
                "as_1_verklaard_begin_pct": p1 * 100,
                "as_1_verklaard_eind_pct": q1 * 100,
                "as_2_verklaard_begin_pct": p2 * 100,
                "as_2_verklaard_eind_pct": q2 * 100,
                "n_hip_begin": n1, "n_hip_eind": n2,
            })
        qb, info_b = fit_montage(gesync, perioden, False)
        qe, info_e = fit_montage(gesync, perioden, True)
        delta = float(np.degrees((qe * qb.inv()).magnitude()))
        montage.append({"conditie": conditie, "q_begin": qb, "q_eind": qe})
        samenvatting.append({
            "conditie": conditie,
            "montage_begin_eind_deg": delta,
            "montage_begin_punten": info_b["n_hipflexion_punten"],
            "montage_eind_punten": info_e["n_hipflexion_punten"],
            "montage_begin_richting_rmse_deg": info_b["richting_rmse_hipflexion_deg"],
            "montage_eind_richting_rmse_deg": info_e["richting_rmse_hipflexion_deg"],
            "montage_begin_zwaarte_residu_deg": info_b["zwaartekracht_residu_deg"],
            "montage_eind_zwaarte_residu_deg": info_e["zwaartekracht_residu_deg"],
            "montage_begin_identificeerbaarheid": info_b["singular_ratio_2_over_1"],
            "montage_eind_identificeerbaarheid": info_e["singular_ratio_2_over_1"],
        })

    if not details:
        print(f"Geen analyse voor {map_deelnemer.name}")
        return
    df = pd.DataFrame(details)
    df.to_csv(uitvoer / "13_per_sensor_begin_eind.csv", index=False)
    dmont = pd.DataFrame(samenvatting)
    dmont.to_csv(uitvoer / "13_montage_begin_eind.csv", index=False)
    print(f"\n=== {map_deelnemer.name.upper()} – SENSORCONTROLE BEGIN/EIND ===")
    print(df[["conditie", "sensor", "zwaarte_begin_eind_deg", "hipflexion_as_begin_eind_deg",
              "gyro_rms_eind_deg_s"]].round(2).to_string(index=False))
    print("\nRelatieve montagerotatie, afzonderlijk met begin- EN eindstilstand:")
    print(dmont[["conditie", "montage_begin_eind_deg", "montage_begin_richting_rmse_deg",
                 "montage_eind_richting_rmse_deg", "montage_eind_identificeerbaarheid"]]
          .round(2).to_string(index=False))
    if len(montage) == 2:
        d1 = float(np.degrees((montage[1]["q_begin"] * montage[0]["q_begin"].inv()).magnitude()))
        d2 = float(np.degrees((montage[1]["q_eind"] * montage[0]["q_eind"].inv()).magnitude()))
        print(f"Montageverschil VOOR/NA bij beginsync: {d1:.2f}°")
        print(f"Montageverschil VOOR/NA bij eindsync: {d2:.2f}°")
    if (df["gyro_rms_eind_deg_s"] > 3.0).any():
        print("WAARSCHUWING: de eindstilstand lijkt bij minstens één sensor onrustig.")
        print("De eindzwaartekracht en gyrobias kunnen daardoor onbetrouwbaar zijn.")
    print("Interpretatie: deze getallen kunnen een montageverandering signaleren,")
    print("maar bepalen niet welk van de twee sensoren bewoog. Vergelijk video en bevestigingsfoto's.")
    print("Ook een afwijkende houding of hip-flexion-uitvoering kan deze uitkomsten verklaren.")
    print("Bestanden opgeslagen in:", uitvoer)


def main():
    if not HOOFDMAP.is_dir():
        raise FileNotFoundError(f"Kan niet vinden: {HOOFDMAP}")
    deelnemers = sorted(p for p in HOOFDMAP.glob("test_*") if p.is_dir())
    if not deelnemers:
        raise FileNotFoundError("Geen test_*-mappen gevonden")
    for deelnemer in deelnemers:
        if not all((deelnemer / naam).is_dir() for naam in knie.CONDITIES.values()):
            continue
        try:
            controle_deelnemer(deelnemer)
        except (ValueError, RuntimeError) as exc:
            print(f"FOUT BIJ {deelnemer.name}: {exc}")


if __name__ == "__main__":
    main()
