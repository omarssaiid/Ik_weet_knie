"""IK WEET KNIE – IMU-metingen vóór en ná wall-sit (meerdere proefpersonen).

Plaats dit script in de map 'Ik weet knie'. Verwachte structuur:

    Ik weet knie/
        analyse_voor_na_wallsit.py
        Loop experiment/
            test_1/
                voor wallsit/   (CSV-bestanden van drie IMU's)
                na wallsit/     (CSV-bestanden van drie IMU's)
            test_2/
                voor wallsit/
                na wallsit/

Meetprotocol per conditie:
    Video begint -> rond video-t=2 s een stomp als video/IMU-anker;
    5 s stilstaan -> 5x hip flexion -> 5x single-leg squat (ca. 60 graden)
    -> 5x step landing -> 5x hip flexion -> 5 s stilstaan.
    Tussen condities: wall-sit tot vermoeidheid.

STAP A: ontdek alle test_*-mappen, lees beide condities in en maak
        GESCHATTE tijdvakken voor stomp, hip-flexion, squats en landingen.
        Sla deze op als 00_tijdvakken_controleren.csv per proefpersoon.
STAP B: controleer de tijdvakken aan de hand van de grafieken/video,
        verbeter begin_s/eind_s waar nodig en zet 'bevestigd' op JA.
STAP C: voer het script nog eens uit. Alleen bevestigde tijdvakken
        worden voor synchronisatie, stilstand en vergelijking gebruikt.
STAP D: controleer sensorkanteling met sensorfusie én gyroscoop-only,
        op dezelfde IMU-tijdlijn tijdens de squats.
STAP E: bepaal een voorlopige 3D-montagerotatie van FEMUR LATERAAL naar
        FEMUR FRONT via gelijktijdige hip-flexion-gyroscopen en zwaartekracht.
        Controleer onafhankelijk tijdens de squats de overeenstemming
        van de 3D-femursensorbewegingen. Geen anatomische kalibratie.

De herkenning is heuristisch en kan ernaast zitten. Geen auto-validatie
van anatomische varus-valgus-hoeken. Het script overschrijft een al
gecontroleerd tijdvakkenbestand NIET.

BELANGRIJK: 'voorlopige beweging' is niet automatisch een anatomisch
varus-valgushoek. Dit script claimt GEEN hoeknauwkeurigheid of klinische
knie-instabiliteit, en vergelijkt ook geen onvergelijkbare lokale sensorassen.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation


# ============================================================
# 1. INSTELLINGEN
# ============================================================
HOOFDMAP = Path(__file__).resolve().parent / "Loop experiment"
BASISMAP = None  # automatisch per proefpersoon gezet
UITVOERMAP = None  # automatisch per proefpersoon gezet
INTERPOLATIE_HZ = 100  # Alleen rekenrooster, niet oorspronkelijke meetfrequentie
TOON_GRAFIEKEN = False  # Plots worden wel als PNG opgeslagen
SENSORFUSIE_GAIN = 0.02  # Complementaire tiltcorrectie per meetstap; yaw blijft onbekend

SENSOREN = {
    "femur_front": ("234230000760", "femur_front"),
    "femur_lateraal": ("234130000639", "femur_lateraal"),
    "tibia": ("234130000643", "tibia"),
}

CONDITIES = {
    "voor": "voor wallsit",
    "na": "na wallsit",
}

# De definitieve tijdvakken komen uit 00_tijdvakken_controleren.csv.
# Dit dict is de lege standaard, niet gebruiken als ongecontroleerde kalibratie.
LEGE_TIJDVAKKEN = {
    "voor": {
        "stil_begin": None,   # 5 s stilstaan na de stomp
        "sync_begin": None,   # 5x hip flexion vóór oefeningen
        "squats": None,       # 5x single-leg squat
        "landingen": None,    # 5x step landing
        "sync_eind": None,    # 5x hip flexion na oefeningen
        "stil_eind": None,    # 5 s stilstand aan het einde
        "stomp_imu": None,    # impact in IMU-tijd
        "stomp_video": None,  # dezelfde impact op de VIDEO-tijdlijn, per opname
    },
    "na": {
        "stil_begin": None,
        "sync_begin": None,
        "squats": None,
        "landingen": None,
        "sync_eind": None,
        "stil_eind": None,
        "stomp_imu": None,
        "stomp_video": None,
    },
}

# De stomp kan op elke video een andere tijd hebben.
# Die VIDEO-tijd komt uit de per-proefpersoon CSV-regel 'stomp_video'.
# Gebruik nooit een vaste 2 s voor alle opnames.


# ============================================================
# 2. INLEZEN EN CONTROLE
# ============================================================
def lees_csv(map_pad, sensor_id, bestandsdeel, soort):
    """Zoek op ID en suffix, ongeacht de opnamedatum/prefix."""
    patroon = f"*_{sensor_id}_{soort}_stream_{bestandsdeel}.csv"
    gevonden = sorted(map_pad.glob(patroon))
    if len(gevonden) != 1:
        lijst = "\n".join("  " + p.name for p in map_pad.glob("*.csv"))
        raise FileNotFoundError(
            f"Verwacht precies één bestand voor {patroon} in {map_pad}. "
            f"Gevonden: {len(gevonden)}.\nBeschikbare CSV's:\n{lijst}"
        )
    pad = gevonden[0]
    data = pd.read_csv(pad)
    vereist = {"timestamp", "x", "y", "z"}
    if data.empty or not vereist.issubset(data.columns):
        raise ValueError(f"Lege CSV of ontbrekende kolommen in {pad.name}")
    data = data[["timestamp", "x", "y", "z"]].copy()
    for kolom in data.columns:
        data[kolom] = pd.to_numeric(data[kolom], errors="raise")
    if data.isna().any().any():
        raise ValueError(f"Ontbrekende/ongeldige meetwaarden in {pad.name}")
    if not data["timestamp"].is_monotonic_increasing:
        raise ValueError(f"Tijdstempels lopen niet op in {pad.name}")
    if data["timestamp"].duplicated().any():
        raise ValueError(f"Dubbele tijdstempels in {pad.name}")
    return data, pad.name


def xyz(data):
    return data[["x", "y", "z"]].to_numpy(dtype=float)


def grootte(data):
    return np.linalg.norm(xyz(data), axis=1)


def lokale_tijd(data, referentie_timestamp=None):
    """Relatieve seconden; acc kan de begintimestamp van zijn gyro meekrijgen."""
    if referentie_timestamp is None:
        referentie_timestamp = data["timestamp"].iloc[0]
    return (data["timestamp"].to_numpy() - referentie_timestamp) / 1000.0


def lees_meting(conditie, mapnaam):
    map_pad = BASISMAP / mapnaam
    if not map_pad.is_dir():
        raise FileNotFoundError(f"Map bestaat niet: {map_pad}")
    gyro, acc = {}, {}
    overzicht = []
    print(f"\n=== {conditie.upper()} WALL-SIT: CSV-BESTANDEN ===")
    for naam, (sensor_id, deel) in SENSOREN.items():
        gyro[naam], g_file = lees_csv(map_pad, sensor_id, deel, "gyro")
        acc[naam], a_file = lees_csv(map_pad, sensor_id, deel, "acc")
        for soort, frame, bestand in (("gyro", gyro[naam], g_file),
                                     ("acc", acc[naam], a_file)):
            dt = frame["timestamp"].diff().dropna()
            hz = 1000 / dt.mean()
            duur = (frame["timestamp"].iloc[-1] - frame["timestamp"].iloc[0]) / 1000
            overzicht.append({"conditie": conditie, "sensor": naam, "soort": soort,
                              "punten": len(frame), "duur_s": round(duur, 2),
                              "gemiddelde_hz": round(hz, 2), "bestand": bestand})
            print(f"{naam:15s} {soort:4s}: {len(frame):6d} punten, "
                  f"{hz:6.2f} Hz gemiddeld, {duur:6.2f} s")
    return {"gyro": gyro, "acc": acc}, overzicht


# ============================================================
# 3. PLOTJES OM DE PROTOCOLFASEN TE HERKENNEN
# ============================================================
def sla_plot_op(bestandsnaam):
    plt.tight_layout()
    plt.savefig(UITVOERMAP / bestandsnaam, dpi=175, bbox_inches="tight")
    if TOON_GRAFIEKEN:
        plt.show()
    else:
        plt.close()


def plot_overzicht(conditie, meting):
    plt.figure(figsize=(14, 5))
    for naam, data in meting["gyro"].items():
        plt.plot(lokale_tijd(data), grootte(data), label=naam, linewidth=0.85)
    plt.title(f"{conditie.capitalize()} wall-sit – hele IMU-opname")
    plt.xlabel("IMU-tijd vanaf start eigen sensor (s) – nog niet gesynchroniseerd")
    plt.ylabel("Gyroscoopgrootte (°/s)")
    plt.legend()
    plt.grid(alpha=0.25)
    sla_plot_op(f"{conditie}_01_overzicht_gyro.png")


def plot_begin_en_eind(conditie, meting):
    duur = min(lokale_tijd(d)[-1] for d in meting["gyro"].values())
    for deel, grenzen in (("begin", (0, min(30, duur))),
                          ("eind", (max(0, duur - 30), duur))):
        plt.figure(figsize=(13, 4.5))
        for naam, data in meting["gyro"].items():
            tijd = lokale_tijd(data)
            masker = (tijd >= grenzen[0]) & (tijd <= grenzen[1])
            plt.plot(tijd[masker], grootte(data)[masker], label=naam)
        plt.title(f"{conditie.capitalize()} wall-sit – {deel} (stomp / stilstand / hip flexion)")
        plt.xlabel("IMU-tijd (s), per sensor voorlopig eigen nulpunt")
        plt.ylabel("Gyroscoopgrootte (°/s)")
        plt.legend()
        plt.grid(alpha=0.25)
        sla_plot_op(f"{conditie}_02_{deel}_zoom.png")

    # Stomp is een IMPACT: een accelerometerpiek kan beter zichtbaar zijn.
    plt.figure(figsize=(13, 4))
    for naam, data in meting["acc"].items():
        tijd = lokale_tijd(data)
        masker = (tijd >= 0) & (tijd <= min(12, tijd[-1]))
        plt.plot(tijd[masker], grootte(data)[masker], label=naam)
    plt.title(f"{conditie.capitalize()} wall-sit – accelerometer begin (stomp zoeken)")
    plt.xlabel("IMU-tijd (s), nog geen videotijd")
    plt.ylabel("Versnellingsgrootte (m/s²)")
    plt.legend()
    plt.grid(alpha=0.25)
    sla_plot_op(f"{conditie}_03_stomp_accelerometer.png")


# ============================================================
# 4. SYNCHRONISATIE EN BIAS (PAS NA INVOER TIJDVAKKEN)
# ============================================================
def tijdmasker(tijd, periode):
    return (tijd >= periode[0]) & (tijd <= periode[1])


def schat_offset(ref, doel, periode):
    """Vergelijk gyroscoopgrootten tijdens dezelfde hip-flexionbeweging.

    Offset is gerelateerd aan tijd sinds eerste gyrotimestamp van elk apparaat.
    Een 0-ms verschil in de uitkomst bewijst geen perfecte kloksynchronisatie.
    """
    t_ref, t_doel = lokale_tijd(ref), lokale_tijd(doel)
    ref_norm, doel_norm = grootte(ref), grootte(doel)
    tijden = np.arange(periode[0], periode[1], 0.01)
    ref_i = np.interp(tijden, t_ref, ref_norm, left=np.nan, right=np.nan)
    scores = []
    offsets = np.arange(-0.5, 0.5001, 0.01)
    for delta in offsets:
        doel_i = np.interp(tijden + delta, t_doel, doel_norm,
                           left=np.nan, right=np.nan)
        geldig = np.isfinite(ref_i) & np.isfinite(doel_i)
        if geldig.sum() < 50 or np.std(ref_i[geldig]) < 0.01 or np.std(doel_i[geldig]) < 0.01:
            scores.append(np.nan)
        else:
            scores.append(np.corrcoef(ref_i[geldig], doel_i[geldig])[0, 1])
    if not np.any(np.isfinite(scores)):
        raise ValueError(f"Geen bruikbaar synchronisatiesignaal in {periode}")
    beste = int(np.nanargmax(scores))
    return float(np.round(offsets[beste], 3)), float(scores[beste])


def gecorrigeerde_tijd(data, start_timestamp, model):
    """Zet sensortijd om naar de referentietijd van femur_front.

    Voorlopig lineair model: offset verandert tussen twee hip-flexion-
    calibraties. Zonder een betrouwbare eindkalibratie geldt een vaste offset.
    Let op: dit is een synchronisatiecorrectie, geen correctie voor 3D-drift.
    """
    t = lokale_tijd(data, start_timestamp)
    t0, offset_0, helling = model
    return t - (offset_0 + helling * (t - t0))


def interpoleer(data, start_timestamp, model, tijdlijn):
    tijd = gecorrigeerde_tijd(data, start_timestamp, model)
    if np.any(np.diff(tijd) <= 0):
        raise ValueError("Niet-monotone tijd na driftcorrectie")
    uit = {"time": tijdlijn}
    for kolom in ("x", "y", "z"):
        uit[kolom] = np.interp(tijdlijn, tijd, data[kolom],
                              left=np.nan, right=np.nan)
    resultaat = pd.DataFrame(uit)
    if resultaat.isna().any().any():
        raise ValueError("Na interpolatie ontstaan NaN-waarden. Controleer tijdgrenzen.")
    return resultaat


def synchroniseer(conditie, meting, periodes):
    sync_begin = periodes["sync_begin"]
    if sync_begin is None:
        return None

    ref = meting["gyro"]["femur_front"]
    # Model = (midden eerste sync, begin-offset in s, offsethelling in s/s).
    modellen = {"femur_front": (0.0, 0.0, 0.0)}
    print(f"\n=== {conditie.upper()} – IMU SYNCHRONISATIE MET DRIFTCORRECTIE ===")
    t_begin = sum(sync_begin) / 2
    for naam in ("femur_lateraal", "tibia"):
        begin_offset, begin_corr = schat_offset(ref, meting["gyro"][naam], sync_begin)
        eind_offset, eind_corr, helling = None, None, 0.0
        print(f"{naam}: begin {begin_offset:+.3f}s; correlatie {begin_corr:.4f}")
        if periodes["sync_eind"] is not None:
            eind_offset, eind_corr = schat_offset(
                ref, meting["gyro"][naam], periodes["sync_eind"]
            )
            t_eind = sum(periodes["sync_eind"]) / 2
            print(f"  eind {eind_offset:+.3f}s; correlatie {eind_corr:.4f}; "
                  f"verschil {(eind_offset-begin_offset)*1000:+.0f} ms")
            if (t_eind - t_begin > 20 and begin_corr >= 0.85
                    and eind_corr >= 0.85):
                voorstel_helling = (eind_offset - begin_offset) / (t_eind - t_begin)
                if abs(voorstel_helling) <= 0.02:
                    helling = voorstel_helling
                    print(f"  LINEAIRE TIJDCORRECTIE: "
                          f"{helling*1000:+.2f} ms per seconde (voorlopig)")
                else:
                    print("  WAARSCHUWING: extreem verloop; geen automatische driftcorrectie.")
            else:
                print("  WAARSCHUWING: onvoldoende betrouwbare sync; alleen begin-offset gebruikt.")
        else:
            print("  Geen eind-sync: alleen vaste begin-offset gebruikt.")
        modellen[naam] = (t_begin, begin_offset, helling)

    # Vind gedeelde tijdas na tijdscorrectie, voor gyro én accelerometer.
    grenzen = []
    for naam in SENSOREN:
        gyro_start = meting["gyro"][naam]["timestamp"].iloc[0]
        for soort in ("gyro", "acc"):
            tijden = gecorrigeerde_tijd(meting[soort][naam], gyro_start, modellen[naam])
            grenzen.append((tijden[0], tijden[-1]))
    begin = max(g[0] for g in grenzen)
    einde = min(g[1] for g in grenzen)
    tijdlijn = np.arange(np.ceil(begin * INTERPOLATIE_HZ) / INTERPOLATIE_HZ,
                        einde - 1e-8, 1 / INTERPOLATIE_HZ)
    if len(tijdlijn) < 10:
        raise ValueError("Onvoldoende overlappende data tussen alle sensoren.")

    gesync = {"gyro": {}, "acc": {}, "time": tijdlijn}
    for naam in SENSOREN:
        start_ts = meting["gyro"][naam]["timestamp"].iloc[0]
        for soort in ("gyro", "acc"):
            gesync[soort][naam] = interpoleer(
                meting[soort][naam], start_ts, modellen[naam], tijdlijn
            )
    print(f"Gemeenschappelijke tijdas: {len(tijdlijn)} punten op "
          f"{INTERPOLATIE_HZ} Hz, t={tijdlijn[0]:.2f}–{tijdlijn[-1]:.2f}s")

    # Beide kalibratietijdvakken controleren. Correlatie na de correctie
    # is ter interne controle; dezelfde gegevens hebben het model bepaald.
    for label, periode in (("begin", sync_begin),
                           ("eind", periodes["sync_eind"])):
        if periode is None:
            continue
        masker = tijdmasker(tijdlijn, periode)
        if masker.sum() < 5:
            continue
        plt.figure(figsize=(12, 4))
        ref_signaal = grootte(gesync["gyro"]["femur_front"])[masker]
        for naam in SENSOREN:
            signaal = grootte(gesync["gyro"][naam])[masker]
            plt.plot(tijdlijn[masker], signaal, label=naam)
            if naam != "femur_front":
                cc = np.corrcoef(ref_signaal, signaal)[0, 1]
                print(f"  {conditie} sync-{label} na correctie – "
                      f"{naam}: correlatie {cc:.4f}")
        plt.title(f"{conditie.capitalize()} – sync {label} na tijdcorrectie")
        plt.xlabel("IMU-tijd (s) t.o.v. femur_front")
        plt.ylabel("Gyroscoopgrootte (°/s)")
        plt.legend()
        plt.grid(alpha=0.25)
        sla_plot_op(f"{conditie}_04_synchronisatie_{label}_driftcorrectie.png")

    # Exporteer het toegepaste synchronisatiemodel voor transparantie.
    modelrijen = [
        {"conditie": conditie, "sensor": naam, "t0_s": mod[0],
         "offset_begin_s": mod[1], "offsethelling_s_per_s": mod[2],
         "methode": "lineair" if mod[2] else "constant"}
        for naam, mod in modellen.items()
    ]
    pd.DataFrame(modelrijen).to_csv(
        UITVOERMAP / f"{conditie}_04_synchronisatiemodel.csv", index=False
    )


    # ONAFHANKELIJKE SYNCHRONISATIECONTROLE TIJDENS SQUATS
    if periodes["squats"] is not None:

        squat_start, squat_eind = periodes["squats"]
        controleperiode = (squat_start + 1, squat_eind - 1)

        # Meet tijdsverschil in de oorspronkelijke squatdata
        offset_midden, corr_midden = schat_offset(ref, meting["gyro"]["femur_lateraal"], controleperiode)

        # Bereken welk tijdsverschil het driftmodel voorspelt
        t_midden = sum(controleperiode) / 2
        t0, offset_begin, helling = modellen["femur_lateraal"]
        offset_voorspeld = offset_begin + helling * (t_midden - t0)

        verschil_ms = (offset_midden - offset_voorspeld) * 1000

        print(f"\n=== {conditie.upper()} - CONTROLE TIJDENS SQUATS ===")
        print(f"Gemeten offset: {offset_midden:+.3f} s")
        print(f"Voorspelde offset: {offset_voorspeld:+.3f} s")
        print(f"Verschil: {verschil_ms:+.1f} ms")
        print(f"Correlatie: {corr_midden:.4f}")

        # Visuele controle na tijdcorrectie
        masker = tijdmasker(tijdlijn, controleperiode)

        plt.figure(figsize=(12, 4))
        for naam in ("femur_front", "femur_lateraal"):
            plt.plot(tijdlijn[masker], grootte(gesync["gyro"][naam])[masker],label=naam)

        plt.title(f"{conditie.upper()} - synchronisatie tijdens squats")
        plt.xlabel("Tijd (s)")
        plt.ylabel("Gyroscoopgrootte (°/s)")
        plt.legend()
        plt.grid()
        sla_plot_op(f"{conditie}_05_sync_squats.png")

    return gesync


def controleer_stilstand(conditie, gesync, periode):
    if periode is None:
        return []
    masker = tijdmasker(gesync["time"], periode)
    if masker.sum() < 25:
        raise ValueError(f"Te weinig monsters in stilstandinterval {periode}")
    print(f"\n=== {conditie.upper()} – STILSTANDSCONTROLE ({periode}) ===")
    rijen = []
    for naam in SENSOREN:
        gyro_stil = xyz(gesync["gyro"][naam])[masker]
        acc_stil = xyz(gesync["acc"][naam])[masker]
        bias = gyro_stil.mean(axis=0)
        rest = gyro_stil - bias
        rms_stil = float(np.sqrt(np.mean(np.sum(rest ** 2, axis=1))))
        norm_acc = np.linalg.norm(acc_stil, axis=1)
        mean_acc = float(np.mean(norm_acc))
        std_acc = float(np.std(norm_acc))
        print(f"{naam}: bias={np.round(bias, 3)} °/s; "
              f"gyro-RMS na middeling={rms_stil:.2f} °/s; "
              f"acc={mean_acc:.3f}±{std_acc:.3f} m/s²")
        if rms_stil > 3.0:
            print("  WAARSCHUWING: stilstand lijkt onrustig; "
                  "bias mogelijk door beweging beïnvloed!")
        rijen.append({"conditie": conditie, "sensor": naam,
                     "bias_x_deg_s": bias[0], "bias_y_deg_s": bias[1],
                     "bias_z_deg_s": bias[2], "gyro_stil_rms_deg_s": rms_stil,
                     "acc_gem_m_s2": mean_acc, "acc_std_m_s2": std_acc})
    return rijen


# ============================================================
# 4B. SENSORFUSIE: VOORLOPIGE 3D-ORIËNTATIE EN SENSOR-KANTELING
# ============================================================
def bereken_sensororientatie(gyro_df, acc_df, stil_periode, gain=SENSORFUSIE_GAIN):
    """Bepaal rotatie en kanteling sinds STILSTAAN, niet anatomische kniehoek.

    Gyroscoop (deg/s) en accelerometer (m/s²) moeten al op de gedeelde
    tijdlijn staan. De zwaartekracht corrigeert tilt, NIET absolute yaw.
    We starten pas NA de stilstand, zodat de eerdere stomp de beginoriëntatie
    niet vervuilt. Heftige lineaire versnellingen worden niet als zwaartekracht
    gebruikt bij de correctie.
    """
    if not np.isfinite(gain) or not 0 <= gain <= 1:
        raise ValueError(f"Ongeldige sensorfusie-gain: {gain}")
    tijd = gyro_df["time"].to_numpy(dtype=float)
    if len(gyro_df) != len(acc_df) or not np.allclose(
        tijd, acc_df["time"].to_numpy(dtype=float), rtol=0, atol=1e-8
    ):
        raise ValueError("Gyroscoop en accelerometer liggen niet op dezelfde tijdas")
    g_raw = xyz(gyro_df)
    a_raw = xyz(acc_df)
    if not np.all(np.isfinite(g_raw)) or not np.all(np.isfinite(a_raw)):
        raise ValueError("Ontbrekende of ongeldige IMU-data voor sensorfusie")
    stil = tijdmasker(tijd, stil_periode)
    if np.count_nonzero(stil) < 30:
        raise ValueError(f"Te weinig stilstaande meetpunten: {stil_periode}")

    # Gyro-offset en beginrichting tijdens echte stilstand schatten.
    bias = g_raw[stil].mean(axis=0)
    a_init = a_raw[stil].mean(axis=0)
    a_init_norm = float(np.linalg.norm(a_init))
    if not np.isfinite(a_init_norm) or a_init_norm < 1:
        raise ValueError("Geen betrouwbare versnelling in het stilstandinterval")
    a_init = a_init / a_init_norm

    # Bereken alleen vanaf het einde van het stilstandblok.
    i0 = int(np.searchsorted(tijd, stil_periode[1], side="right"))
    if i0 >= len(tijd) - 5:
        raise ValueError("Geen voldoende gegevens na stilstand")
    t = tijd[i0:]
    gyro = np.deg2rad(g_raw[i0:] - bias)
    acc = a_raw[i0:]

    # De gemeten richting van de zwaartekrachtsgerelateerde versnelling
    # wordt op wereld-verticaal uitgelijnd. Absolute heading blijft onbekend.
    orientatie = Rotation.align_vectors([[0.0, 0.0, 1.0]], [a_init])[0]
    quats = np.zeros((len(t), 4), dtype=float)
    quats[0] = orientatie.as_quat()  # scipy: [x, y, z, w]

    for i in range(1, len(t)):
        dt = t[i] - t[i - 1]
        if dt <= 0 or dt > 0.1:
            raise ValueError("Ongeldige tijdstap voor oriëntatieberekening")

        # Rotatie voorspellen via gyroscoopintegratie.
        omega = (gyro[i - 1] + gyro[i]) / 2
        orientatie = orientatie * Rotation.from_rotvec(omega * dt)

        # Kleine tilt-correctie via accelerometer als |a| dicht bij g is.
        a_norm = np.linalg.norm(acc[i])
        if gain > 0 and np.isfinite(a_norm) and abs(a_norm - 9.81) < 0.6:
            waargenomen = orientatie.apply(acc[i] / a_norm)
            fout_as = np.cross(waargenomen, [0.0, 0.0, 1.0])
            orientatie = Rotation.from_rotvec(gain * fout_as) * orientatie

        quats[i] = orientatie.as_quat()

    orientaties = Rotation.from_quat(quats)
    # Hoeveel is de oorspronkelijke verticale sensorrichting gekanteld?
    # Dit is NIET de knie-flexiehoek: femur en tibia bewegen allebei.
    begin_vec = orientaties[0].apply(a_init)
    huidige_vecs = orientaties.apply(a_init)
    cosinus = np.clip(huidige_vecs @ begin_vec, -1.0, 1.0)
    kanteling = np.degrees(np.arccos(cosinus))
    return t, orientaties, kanteling


def plot_sensororientaties(conditie, gesync, periodes):
    """Stap 9/10: vergelijk sensorfusie met gyroscoop-only tijdens squats.

    Beide methoden gebruiken hetzelfde stilstandinterval, gyro-bias, tijdas,
    initiële tilt en hetzelfde kantelingsbegrip. Alleen de accelerometer-
    correctie tijdens de dynamische beweging is anders (gain=0 of >0).

    De femursensoren zitten op hetzelfde segment, maar verschillen kunnen
    ook ontstaan door sensorbevestiging, huidbeweging en as-/kalibratiefouten.
    Een kleinere RMSE betekent NIET automatisch hogere hoeknauwkeurigheid.
    """
    stil = periodes["stil_begin"]
    squats = periodes["squats"]
    if stil is None or squats is None:
        print(f"{conditie}: stilstand/squatperiode ontbreekt; oriëntatie overgeslagen.")
        return

    uitvoer = None
    t_ref = None
    kantelingen_fusie = {}
    kantelingen_gyro = {}
    orientaties_fusie = {}

    for naam in SENSOREN:
        tijd_fusie, orientatie_fusie, tilt_fusie = bereken_sensororientatie(
            gesync["gyro"][naam], gesync["acc"][naam], stil,
            gain=SENSORFUSIE_GAIN
        )
        tijd_gyro, orientatie_gyro, tilt_gyro = bereken_sensororientatie(
            gesync["gyro"][naam], gesync["acc"][naam], stil,
            gain=0.0
        )
        if tijd_fusie.shape != tijd_gyro.shape or not np.allclose(
            tijd_fusie, tijd_gyro, rtol=0, atol=1e-9
        ):
            raise ValueError(f"Ongelijke tijdassen bij {naam}")

        if uitvoer is None:
            t_ref = tijd_fusie
            uitvoer = pd.DataFrame({"time_s": t_ref})
        elif not np.allclose(t_ref, tijd_fusie, rtol=0, atol=1e-9):
            raise ValueError("De drie sensoren hebben niet dezelfde tijdas")

        kantelingen_fusie[naam] = tilt_fusie
        orientaties_fusie[naam] = orientatie_fusie
        kantelingen_gyro[naam] = tilt_gyro
        uitvoer[f"tilt_{naam}_deg"] = tilt_fusie  # oude kolomnaam behouden
        uitvoer[f"tilt_gyro_only_{naam}_deg"] = tilt_gyro

        # Rotatie-CSV's zijn in Scipy-volgorde x,y,z,w, GEEN anatomische assen.
        for methode, orientatie in (("", orientatie_fusie),
                                    ("gyro_only_", orientatie_gyro)):
            quat = orientatie.as_quat()
            for k, asnaam in enumerate("xyzw"):
                uitvoer[f"q_{methode}{naam}_{asnaam}"] = quat[:, k]

    masker = tijdmasker(t_ref, squats)
    if np.count_nonzero(masker) < 25:
        raise ValueError(f"Te weinig datapunten tijdens squats: {squats}")

    def rmse(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return float(np.sqrt(np.mean((a[masker] - b[masker]) ** 2)))

    rmse_fusie = rmse(kantelingen_fusie["femur_front"],
                      kantelingen_fusie["femur_lateraal"])
    rmse_gyro = rmse(kantelingen_gyro["femur_front"],
                     kantelingen_gyro["femur_lateraal"])

    print(f"\n=== {conditie.upper()} – CONTROLE SENSORFUSIE TIJDENS SQUATS ===")
    print(f"Sensorfusie (gyro + acc): femur onderlinge RMSE = {rmse_fusie:.2f}°")
    print(f"Alleen gyroscoop:         femur onderlinge RMSE = {rmse_gyro:.2f}°")
    print(f"Verschil fusie minus gyro-only RMSE = {rmse_fusie-rmse_gyro:+.2f}°")
    print("LET OP: onderlinge overeenkomst is GEEN nauwkeurigheid t.o.v. echte kniehoek.")
    print("Echte varus/valgus vereist een onafhankelijk gevalideerde anatomische kalibratie.")

    # Per sensor: verschil tussen de methoden in hetzelfde tijdvak.
    rijen = []
    for naam in SENSOREN:
        verschil_methoden = rmse(kantelingen_fusie[naam], kantelingen_gyro[naam])
        rijen.append({
            "conditie": conditie, "sensor": naam,
            "squat_start_s": round(float(squats[0]), 3),
            "squat_eind_s": round(float(squats[1]), 3),
            "rmse_fusie_vs_gyro_only_deg": round(verschil_methoden, 4),
            "femur_rmse_sensorfusie_deg": round(rmse_fusie, 4),
            "femur_rmse_gyro_only_deg": round(rmse_gyro, 4),
        })
        print(f"  {naam:15s} | verschil tussen methoden: {verschil_methoden:.2f}°")

    pd.DataFrame(rijen).to_csv(
        UITVOERMAP / f"{conditie}_10_sensorfusie_gyroonly_vergelijking.csv", index=False
    )

    # Oude stap-9 output behouden voor bestaande analyses.
    uitvoer.to_csv(
        UITVOERMAP / f"{conditie}_09_sensororientaties_verkennend.csv",
        index=False
    )

    for methode, kantelingen, uitvoernaam, titel in (
        ("sensorfusie", kantelingen_fusie,
         f"{conditie}_09_sensor_kanteling_squats.png", "sensorfusie (gyro + acc)"),
        ("gyro-only", kantelingen_gyro,
         f"{conditie}_10_gyro_only_kanteling_squats.png", "alleen gyroscoop"),
    ):
        plt.figure(figsize=(12, 4.5))
        for naam in SENSOREN:
            plt.plot(t_ref[masker], kantelingen[naam][masker], label=naam)
        plt.title(f"{conditie.upper()} – sensorkanteling squats – {titel}")
        plt.xlabel("IMU-tijd t.o.v. femur front (s)")
        plt.ylabel("Kanteling t.o.v. standpositie (°)")
        plt.grid(alpha=0.25)
        plt.legend()
        sla_plot_op(uitvoernaam)

    # Eén aanvullende figuur met beide methoden per femursensor.
    plt.figure(figsize=(12, 4.5))
    for naam in ("femur_front", "femur_lateraal"):
        plt.plot(t_ref[masker], kantelingen_fusie[naam][masker],
                 label=f"{naam} – fusie")
        plt.plot(t_ref[masker], kantelingen_gyro[naam][masker], "--",
                 label=f"{naam} – alleen gyro")
    plt.title(f"{conditie.upper()} – effect accelerometercorrectie tijdens squats")
    plt.xlabel("IMU-tijd t.o.v. femur front (s)")
    plt.ylabel("Kanteling t.o.v. standpositie (°)")
    plt.legend()
    plt.grid(alpha=0.25)
    sla_plot_op(f"{conditie}_10_femursensoren_fusie_versus_gyro.png")
    return {"time": t_ref, "fusie": orientaties_fusie}



# ============================================================
# STAP 11. CO-REGISTRATIE VAN DE TWEE FEMURSENSOREN
# ============================================================
# Let op: dit schat hoe de twee meetassen van sensoren op HETZELFDE
# bovenbeen ten opzichte van elkaar gedraaid zijn. Het berekent NIET
# de anatomische assen van femur of tibia en geen knievarus/valgus.

def hoek_tussen_vectoren_deg(a, b):
    """Hoek tussen overeenkomstige 3D-vectoren, in graden."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    product = np.sum(a * b, axis=-1)
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.degrees(np.arccos(np.clip(product / np.maximum(norm, 1e-12), -1, 1)))


def bepaal_montagerotatie_femur(gesync, periodes):
    """Schat rotatie Q: femur_lateraal lokale XYZ -> femur_front lokale XYZ.

    Kalibratie: uitsluitend hip-flexion aan het BEGIN, plus het stilstaande
    zwaartekrachtvectorpaar. Squats worden NIET in de kalibratie gebruikt:
    dat is een afzonderlijke controle. Geschikt als voorlopige sensor-
    tot-sensor-registratie, niet als anatomische sensor-tot-bot-kalibratie.
    """
    stil = periodes["stil_begin"]
    sync = periodes["sync_begin"]
    if stil is None or sync is None:
        raise ValueError("Bevestigd stil_begin en sync_begin zijn verplicht voor stap 11")
    tijd = gesync["time"]
    ms = tijdmasker(tijd, stil)
    if np.count_nonzero(ms) < 30:
        raise ValueError("Te weinig geldige stilstand voor stap 11")

    front_raw = xyz(gesync["gyro"]["femur_front"])
    lateraal_raw = xyz(gesync["gyro"]["femur_lateraal"])
    front = front_raw - np.mean(front_raw[ms], axis=0)
    lateraal = lateraal_raw - np.mean(lateraal_raw[ms], axis=0)
    zwaarte_front = np.mean(xyz(gesync["acc"]["femur_front"])[ms], axis=0)
    zwaarte_lateraal = np.mean(xyz(gesync["acc"]["femur_lateraal"])[ms], axis=0)
    zwaarte_front /= np.linalg.norm(zwaarte_front)
    zwaarte_lateraal /= np.linalg.norm(zwaarte_lateraal)

    s_front = np.linalg.norm(front, axis=1)
    s_lateraal = np.linalg.norm(lateraal, axis=1)
    ratio = s_front / np.maximum(s_lateraal, 1e-6)
    bruikbaar = (tijdmasker(tijd, sync) &
                 (s_front > 30) & (s_lateraal > 30) &
                 (s_front < 600) & (s_lateraal < 600) &
                 (ratio > 0.65) & (ratio < 1.55))
    kandidaten = np.flatnonzero(bruikbaar)
    stap = max(1, round(INTERPOLATIE_HZ / 12))  # max circa 12 Hz
    indices = kandidaten[::stap]
    if len(indices) < 10:
        raise ValueError(f"Onvoldoende gezamenlijke hip-flexionbeweging: {len(indices)} bruikbare punten")

    af = front[indices] / s_front[indices, None]
    al = lateraal[indices] / s_lateraal[indices, None]
    selectie = np.ones(len(indices), dtype=bool)
    Q = Rotation.identity()
    for _ in range(3):
        n = int(np.count_nonzero(selectie))
        # Zwaartekracht tijdens stilstand is een tweede ruimtelijke richting.
        # Een groot maar eindig gewicht voorkomt dominantie door gyro-samples.
        doelen = np.vstack((af[selectie], zwaarte_front[None, :]))
        bronnen = np.vstack((al[selectie], zwaarte_lateraal[None, :]))
        gewichten = np.concatenate((np.ones(n), [max(4.0, 0.3*n)]))
        Q, _ = Rotation.align_vectors(doelen, bronnen, weights=gewichten)
        fouten = hoek_tussen_vectoren_deg(af, Q.apply(al))
        grens = max(20.0, float(np.percentile(fouten, 85)))
        nieuw = fouten <= grens
        if np.count_nonzero(nieuw) < 10:
            break
        selectie = nieuw

    # Resultaat opnieuw fitten op uiteindelijke selectie.
    n = int(np.count_nonzero(selectie))
    doelen = np.vstack((af[selectie], zwaarte_front[None, :]))
    bronnen = np.vstack((al[selectie], zwaarte_lateraal[None, :]))
    gewichten = np.concatenate((np.ones(n), [max(4.0, 0.3*n)]))
    # Twee NIET-parallelle richtingen zijn minimaal nodig. Controleer
    # of de gegevens genoeg 3D-informatie voor één rotatie bevatten.
    matrix = np.einsum('n,ni,nj->ij', gewichten, doelen, bronnen)
    singular = np.linalg.svd(matrix, compute_uv=False)
    verhouding = float(singular[1] / max(singular[0], 1e-12))
    if verhouding < 0.03:
        raise ValueError(f"Rotatie niet betrouwbaar identificeerbaar (tweede singular ratio {verhouding:.3f})")
    Q, _ = Rotation.align_vectors(doelen, bronnen, weights=gewichten)
    richting_residu = hoek_tussen_vectoren_deg(af[selectie], Q.apply(al[selectie]))
    zwaarte_residu = float(hoek_tussen_vectoren_deg(zwaarte_front, Q.apply(zwaarte_lateraal)))
    return Q, front, lateraal, {
        "n_hipflexion_punten": n,
        "singular_ratio_2_over_1": verhouding,
        "richting_rmse_hipflexion_deg": float(np.sqrt(np.mean(richting_residu**2))),
        "zwaartekracht_residu_deg": zwaarte_residu,
    }


def controleer_femur_3d_uitlijning(conditie, gesync, periodes, oriëntaties):
    """Vergelijk 3D-femursensorbeweging na Q-kalibratie; onafhankelijk in squats."""
    if oriëntaties is None or periodes["squats"] is None:
        print(f"{conditie}: stap 11 overgeslagen: ontbrekende oriëntatie/squats")
        return
    try:
        Q, gf, gl, info = bepaal_montagerotatie_femur(gesync, periodes)
    except (ValueError, RuntimeError) as exc:
        print(f"{conditie.upper()} – STAP 11 NIET BESCHIKBAAR: {exc}")
        print("Geen sensor-uitlijningsclaim gedaan. Stappen 1–10 blijven geldig.")
        pd.DataFrame([{"conditie": conditie, "status": "onvoldoende kalibratie",
                       "reden": str(exc)}]).to_csv(
            UITVOERMAP / f"{conditie}_11_femur_montagekwaliteit.csv", index=False)
        return

    tijd = gesync["time"]
    mask = tijdmasker(tijd, periodes["squats"])
    t_ori = oriëntaties["time"]
    mask_ori = tijdmasker(t_ori, periodes["squats"])
    if np.count_nonzero(mask_ori) < 30:
        print(f"{conditie}: minder dan 30 oriëntatiemetingen in squatinterval")
        return

    # Q zet de LATERALE SENSORASSEN om naar FRONT-SENSORASSEN.
    # De wereld-yaw van de twee onafhankelijk gefuseerde oriëntaties is
    # onbekend. Lijn de twee wereldstelsels alleen op de START uit;
    # controleer vervolgens of hun tijdsafhankelijke beweging overeenkomt.
    rf = oriëntaties["fusie"]["femur_front"]
    rl = oriëntaties["fusie"]["femur_lateraal"]
    wereld_lat_naar_front = rf[0] * Q * rl[0].inv()
    rl_in_front_world = wereld_lat_naar_front * rl * Q.inv()
    verschil = rf.inv() * rl_in_front_world
    verschil_deg = np.degrees(verschil.magnitude())
    rotvec = np.degrees(verschil.as_rotvec())
    rmse_ori = float(np.sqrt(np.mean(verschil_deg[mask_ori]**2)))
    mediaan_ori = float(np.median(verschil_deg[mask_ori]))
    max_ori = float(np.max(verschil_deg[mask_ori]))

    # Valideer gyro-matching op squats en eind-sync; beide zijn BUITEN
    # de begin-hip-flexion-fit gehouden.
    gl_omgezet = Q.apply(gl)
    controles = {}
    for naam in ("squats", "sync_eind"):
        periode = periodes.get(naam)
        if periode is None:
            controles[f"{naam}_gyro_rmse_deg_s"] = np.nan
            controles[f"{naam}_richting_rmse_deg"] = np.nan
            continue
        m = tijdmasker(tijd, periode)
        rms_snelheid = float(np.sqrt(np.mean(np.sum((gf[m] - gl_omgezet[m])**2, axis=1)))) if np.count_nonzero(m) >= 20 else np.nan
        sterk = m & (np.linalg.norm(gf, axis=1) > 30) & (np.linalg.norm(gl, axis=1) > 30)
        hoek_rmse = (float(np.sqrt(np.mean(hoek_tussen_vectoren_deg(gf[sterk], gl_omgezet[sterk])**2)))
                     if np.count_nonzero(sterk) >= 10 else np.nan)
        controles[f"{naam}_gyro_rmse_deg_s"] = rms_snelheid
        controles[f"{naam}_richting_rmse_deg"] = hoek_rmse

    print(f"\n=== {conditie.upper()} – STAP 11: FEMUR-SENSORASSEN 3D UITLIJNEN ===")
    print(f"Kalibratie: begin-hip-flexion + beginstilstand ({info['n_hipflexion_punten']} samples)")
    print(f"Gyro-richtings-RMSE binnen kalibratie: {info['richting_rmse_hipflexion_deg']:.2f}°")
    print(f"Zwaartekrachtresidu na montage-uitlijning: {info['zwaartekracht_residu_deg']:.2f}°")
    print(f"Onafhankelijke squatcontrole, 3D-verschil: RMSE {rmse_ori:.2f}°, mediaan {mediaan_ori:.2f}°, maximum {max_ori:.2f}°")
    print(f"Gyrovectoren in squats: RMSE {controles['squats_gyro_rmse_deg_s']:.2f} °/s")
    print("Let op: dit is reproduceerbaarheid tussen sensoren op het femur,")
    print("GEEN anatomische femur-as of varus-valgushoek van de knie.")
    if info["zwaartekracht_residu_deg"] > 10 or info["richting_rmse_hipflexion_deg"] > 20:
        print("WAARSCHUWING: montage-uitlijning mogelijk onvoldoende betrouwbaar; controleer bevestiging/synchronisatie.")

    kalibratie = {"conditie": conditie, "status": "verkennende sensor-tot-sensor-uitlijning",
                  "q_lat_naar_front_x": float(Q.as_quat()[0]),
                  "q_lat_naar_front_y": float(Q.as_quat()[1]),
                  "q_lat_naar_front_z": float(Q.as_quat()[2]),
                  "q_lat_naar_front_w": float(Q.as_quat()[3]),
                  "squat_3d_rmse_deg": rmse_ori,
                  "squat_3d_mediaan_deg": mediaan_ori,
                  "squat_3d_max_deg": max_ori,
                  **info, **controles}
    pd.DataFrame([kalibratie]).to_csv(
        UITVOERMAP / f"{conditie}_11_femur_montagekwaliteit.csv", index=False)

    df = pd.DataFrame({"time_s": t_ori[mask_ori],
                       "3d_sensorverschil_deg": verschil_deg[mask_ori],
                       "rotvec_front_x_deg_niet_anatomisch": rotvec[mask_ori, 0],
                       "rotvec_front_y_deg_niet_anatomisch": rotvec[mask_ori, 1],
                       "rotvec_front_z_deg_niet_anatomisch": rotvec[mask_ori, 2]})
    df.to_csv(UITVOERMAP / f"{conditie}_11_femur_3d_squats.csv", index=False)

    plt.figure(figsize=(12, 4.5))
    plt.plot(t_ori[mask_ori], verschil_deg[mask_ori],
             label="3D-rotatieverschil femursensoren")
    plt.axhline(rmse_ori, color="gray", linestyle="--",
                label=f"RMSE: {rmse_ori:.1f}°")
    plt.xlabel("IMU-tijd t.o.v. femur front (s)")
    plt.ylabel("Verschil sensormontagegecorrigeerde rotaties (°)")
    plt.title(f"{conditie.upper()} – femur 3D-consistentie tijdens squats (geen kniehoek)")
    plt.legend()
    plt.grid(alpha=0.25)
    sla_plot_op(f"{conditie}_11_femur_3d_consistentie_squats.png")

    fig, assen = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    for k, asnaam in enumerate("xyz"):
        assen[k].plot(tijd[mask], gf[mask, k], label="femur_front", linewidth=1)
        assen[k].plot(tijd[mask], gl_omgezet[mask, k],
                      label="femur_lateraal in front-assen", linewidth=1, alpha=.8)
        assen[k].set_ylabel(f"gyro {asnaam} (°/s)")
        assen[k].grid(alpha=0.2)
    assen[0].legend()
    assen[-1].set_xlabel("IMU-tijd t.o.v. femur front (s)")
    fig.suptitle(f"{conditie.upper()} – gyroscoopassen na voorlopige montage-uitlijning")
    sla_plot_op(f"{conditie}_11_femur_gyroassen_uitgelijnd.png")

# ============================================================
# 5. VERGELIJKEN VAN SQUATS EN LANDINGEN (EXPLORATIEF)
# ============================================================
def samenvatting_beweging(conditie, gesync, periodes):
    rijen = []
    t = gesync["time"]
    for activiteit in ("squats", "landingen"):
        periode = periodes[activiteit]
        if periode is None:
            continue
        masker = tijdmasker(t, periode)
        if masker.sum() < 25:
            raise ValueError(f"Tijdvak {activiteit}: {periode} bevat te weinig data")
        plt.figure(figsize=(12, 4.5))
        for naam in SENSOREN:
            snelheid = grootte(gesync["gyro"][naam])[masker]
            plt.plot(t[masker], snelheid, label=naam)
            rijen.append({"conditie": conditie, "activiteit": activiteit,
                         "sensor": naam, "duur_s": periode[1] - periode[0],
                         "gem_gyro_grootte_deg_s": float(np.mean(snelheid)),
                         "rms_gyro_grootte_deg_s": float(np.sqrt(np.mean(snelheid ** 2))),
                         "max_gyro_grootte_deg_s": float(np.max(snelheid))})
        plt.title(f"{conditie.capitalize()} wall-sit – {activiteit} (ruwe bewegingsintensiteit)")
        plt.xlabel("IMU-tijd (s)")
        plt.ylabel("Gyroscoopgrootte (°/s)")
        plt.legend()
        plt.grid(alpha=0.25)
        sla_plot_op(f"{conditie}_05_{activiteit}.png")

    # Detecteer mogelijke landingsmomenten
    if periodes["landingen"] is not None:
        t = gesync["time"]
        mask = tijdmasker(t, periodes["landingen"])

        tijd = t[mask]
        signaal = grootte(gesync["gyro"]["femur_lateraal"])[mask]

        pieken, _ = find_peaks(signaal, height=400, prominence=300, distance=int(4 * INTERPOLATIE_HZ))

        print(f"\n{conditie.upper()} - LANDINGSPIEKEN")
        print("Aantal kandidaten:", len(pieken))
        print("Tijden:", np.round(tijd[pieken], 2))

        if len(pieken) != 5:
            print("WAARSCHUWING: controleer de detectie handmatig.")

        pd.DataFrame({"landing": np.arange(1, len(pieken) + 1), "tijd_s": tijd[pieken], "gyro_piek_deg_s": signaal[pieken]
        }).to_csv(UITVOERMAP / f"{conditie}_06_landing_pieken.csv", index=False)

        plt.figure(figsize=(12, 4))
        plt.plot(tijd, signaal, label="Femur lateraal")
        plt.scatter(tijd[pieken], signaal[pieken], color="red", label="Mogelijke landingen")
        plt.xlabel("Tijd (s)")
        plt.ylabel("Gyroscoopgrootte (°/s)")
        plt.title(f"{conditie.upper()} - vijf landingen")
        plt.legend()
        plt.grid()
        sla_plot_op(f"{conditie}_06_landing_pieken.png")


    # 7. AUTOMATISCHE DETECTIE VAN VIJF SQUATS
    if periodes["squats"] is not None:

        t = gesync["time"]
        mask = tijdmasker(t, periodes["squats"])

        tijd = t[mask]
        signaal = grootte(gesync["gyro"]["femur_front"])[mask]

        # Maak het signaal glad om kleine pieken te verminderen
        glad = gaussian_filter1d(signaal,sigma=0.25 * INTERPOLATIE_HZ)

        # Pas de drempel aan de gemeten beweging aan
        spreiding = np.percentile(glad, 90) - np.percentile(glad, 10)
        drempel = max(8, 0.30 * spreiding)

        # Zoek dominante bewegingspieken
        pieken, _ = find_peaks(glad, prominence=drempel, distance=int(1.4 * INTERPOLATIE_HZ))

        print(f"\n{conditie.upper()} - SQUATPIEKEN")
        print("Aantal kandidaten:", len(pieken))
        print("Tijden:", np.round(tijd[pieken], 2))

        if len(pieken) != 5:
            print("WAARSCHUWING: controleer de pieken handmatig.")

        pd.DataFrame({"kandidaat": np.arange(1, len(pieken) + 1), "tijd_s": tijd[pieken], "gyro_piek_deg_s": glad[pieken]
        }).to_csv(UITVOERMAP / f"{conditie}_07_squat_pieken.csv", index=False)

        plt.figure(figsize=(12, 4))
        plt.plot(tijd, signaal, alpha=0.4, label="Ruw signaal")
        plt.plot(tijd, glad, label="Gefilterd signaal")
        plt.scatter(tijd[pieken], glad[pieken], color="red", label="Mogelijke squatpieken")

        plt.xlabel("Tijd (s)")
        plt.ylabel("Gyroscoopgrootte (°/s)")
        plt.title(f"{conditie.upper()} - squatdetectie")
        plt.legend()
        plt.grid()
        sla_plot_op(f"{conditie}_07_squat_pieken.png")

    
        # Bepaal begin- en eindpunt van iedere squat
        if len(pieken) == 5:

            grenzen = [np.argmin(glad[:pieken[0] + 1])]

            for i in range(4):
                links = pieken[i]
                rechts = pieken[i + 1]

                dal = links + np.argmin(glad[links:rechts + 1])
                grenzen.append(dal)

            laatste = pieken[-1] + np.argmin(glad[pieken[-1]:])
            grenzen.append(laatste)

            resultaten = []

            for i in range(5):
                begin = tijd[grenzen[i]]
                einde = tijd[grenzen[i + 1]]

                resultaten.append({"squat": i + 1, "begin_s": round(begin, 2), "einde_s": round(einde, 2), "piek_s": round(tijd[pieken[i]], 2)})

            df = pd.DataFrame(resultaten)

            print(f"\n{conditie.upper()} - SQUATTIJDVAKKEN")
            print(df.to_string(index=False))

            df.to_csv(UITVOERMAP / f"{conditie}_08_squat_tijdvakken.csv", index=False)

            plt.figure(figsize=(12, 4))
            plt.plot(tijd, glad, label="Gefilterde hoeksnelheid")

            for i in range(5):
                plt.axvspan(tijd[grenzen[i]], tijd[grenzen[i + 1]], alpha=0.15, label=f"Squat {i + 1}")

            plt.xlabel("Tijd (s)")
            plt.ylabel("Hoeksnelheid (°/s)")
            # Laat de grenzen van iedere squat duidelijk zien
            for i, grens in enumerate(grenzen):
                plt.axvline(
                    tijd[grens],
                    color="black",
                    linestyle="--",
                    linewidth=1
                )

            # Nummer iedere squat
            for i in range(5):
                midden = (
                    tijd[grenzen[i]] + tijd[grenzen[i + 1]]
                ) / 2

                plt.text(
                    midden, 0.9 * plt.ylim()[1],
                    f"Squat {i + 1}",
                    ha="center",
                    fontsize=9
                )
            plt.title(f"{conditie.upper()} - vijf squatbewegingen")
            plt.legend()
            plt.grid()

            sla_plot_op(f"{conditie}_08_squat_tijdvakken.png")



    return rijen


# ============================================================
# 6. AUTOMATISCHE VOORSTELLEN: NOOIT ALS GROUND TRUTH BEHANDELEN
# ============================================================
def geschatte_stomp(meting):
    """Zoek grote accelerometerimpact aan begin. Niet automatisch bewezen stomp."""
    ref = meting["acc"]["femur_front"]
    gyro_ref = meting["gyro"]["femur_front"]
    t = lokale_tijd(ref, gyro_ref["timestamp"].iloc[0])
    a = grootte(ref)
    venster = (t >= 0.4) & (t <= min(7, t[-1]))
    if venster.sum() < 5:
        return None, "Geen bruikbaar beginvenster"
    idxs = np.flatnonzero(venster)
    i = idxs[np.argmax(a[venster])]
    if a[i] < 25:  # Alleen een duidelijke impact als kandidaat
        return None, f"Geen sterke impact gevonden; max={a[i]:.1f} m/s²"
    return round(float(t[i]), 2), f"Impactpiek {a[i]:.1f} m/s²; video controleren"


def vijf_ritmische_pieken(meting, begingrens, eindgrens, richting="begin"):
    """Zoek 5 redelijk ritmische gyro-pieken; alleen suggestie voor hip flexion.

    Gebruik één referentiesensor. De verschillende sensoren zijn bij deze
    stap nog NIET onderling gesynchroniseerd.
    """
    data = meting["gyro"]["femur_front"]
    t = lokale_tijd(data)
    g = grootte(data)
    hz = 1 / np.median(np.diff(t))
    glad = gaussian_filter1d(g, sigma=max(1, int(0.055 * hz)))
    zoek = (t >= begingrens) & (t <= eindgrens)
    segment = np.flatnonzero(zoek)
    if len(segment) < 100:
        return None, "Te kort zoekvenster"
    loc, props = find_peaks(
        glad[zoek], height=150, prominence=75,
        distance=max(1, int(0.77 * hz))
    )
    piek_idx = segment[loc]
    mogelijkheden = []
    for i in range(len(piek_idx) - 4):
        indices = piek_idx[i:i + 5]
        tijden = t[indices]
        stappen = np.diff(tijden)
        if np.any((stappen < 0.77) | (stappen > 2.2)):
            continue
        variatie = float(np.std(stappen) / np.mean(stappen))
        if variatie > 0.32:
            continue
        # Gelijkmatige 5 cycli eerder geschikt voor hip flexion dan landingen.
        score = variatie + 0.015 * abs(np.median(stappen) - 1.2)
        mogelijkheden.append((score, float(tijden[0]), float(tijden[-1])))
    if not mogelijkheden:
        return None, "Geen vijf voldoende ritmische pieken gevonden"
    # Eerst: vroegste ritmische reeks; eind: laatste ritmische reeks.
    mogelijkheden.sort(key=lambda x: x[1])
    keuze = mogelijkheden[0] if richting == "begin" else mogelijkheden[-1]
    begin, eind = keuze[1], keuze[2]
    return (round(max(0, begin - 0.45), 2),
            round(min(float(t[-1]), eind + 0.65), 2)), (
            f"5 gyro-pieken; ritmevariatie ca. {keuze[0]:.2f}; visueel controleren")


def zoek_stilste_periode(meting, grens_begin, grens_eind, duur=2.0):
    """Zoek een laag-variatie-interval bij alle drie gyroscopen tegelijk.

    Lage gyro-variatie alleen bewijst stilstand niet: video en acc checken.
    """
    ref = meting["gyro"]["femur_front"]
    t_ref = lokale_tijd(ref)
    best = None
    if grens_eind - grens_begin < duur:
        return None, "Onvoldoende ruimte voor stilstand"
    for start in np.arange(grens_begin, grens_eind - duur + 0.01, 0.2):
        scores = []
        for naam in SENSOREN:
            d = meting["gyro"][naam]
            tt = lokale_tijd(d)
            masker = (tt >= start) & (tt < start + duur)
            if masker.sum() < 40:
                scores = []
                break
            x = xyz(d)[masker]
            scores.append(float(np.sqrt(np.sum(np.var(x, axis=0)))))
        if len(scores) != len(SENSOREN):
            continue
        score = max(scores)
        if best is None or score < best[0]:
            best = (score, float(start), float(start + duur))
    if best is None:
        return None, "Geen volledig venster"
    return (round(best[1], 2), round(best[2], 2)), (
        f"Laagste maximale gyro-spreiding {best[0]:.1f} °/s; kijk of echt stil")


def eerste_landing_indicatie(meting, vanaf, tot):
    """Sterke snelle gyroscooppieken kunnen landingen zijn; nooit zeker."""
    if vanaf is None or tot is None or tot - vanaf < 5:
        return None, "Geen analysevenster"
    ref = meting["gyro"]["femur_lateraal"]
    t = lokale_tijd(ref)
    g = grootte(ref)
    hz = 1 / np.median(np.diff(t))
    glad = gaussian_filter1d(g, sigma=max(1, int(0.025 * hz)))
    zoek = (t >= vanaf) & (t <= tot)
    idx = np.flatnonzero(zoek)
    if idx.size < 30:
        return None, "Te weinig data"
    loc, _ = find_peaks(glad[zoek], height=550, prominence=250,
                        distance=max(1, int(1.0 * hz)))
    if len(loc) < 3:
        return None, f"Maar {len(loc)} sterke pieken; start landingen onzeker"
    # Gaat alleen om voorzichtige splitsuggestie van het oefenblok.
    return round(float(t[idx[loc[0]]]), 2), (
        f"Eerste van {len(loc)} grote pieken; kan landing zijn, video controleren")


def maak_voorstellen(conditie, meting):
    """Maak voorstellen op basis van protocolvolgorde, géén labels als bewezen feit."""
    duur = min(float(lokale_tijd(d)[-1]) for d in meting["gyro"].values())
    stomp, stomp_info = geschatte_stomp(meting)
    eerst_start = (stomp + 3.3) if stomp is not None else 6.0
    sync1, sync1_info = vijf_ritmische_pieken(
        meting, eerst_start, min(25.0, duur - 18.0), "begin"
    )
    sync2, sync2_info = vijf_ritmische_pieken(
        meting, max(duur - 22.0, 40.0), duur - 1.8, "eind"
    )
    if sync1 and sync2 and sync1[1] >= sync2[0] - 4.0:
        sync2 = None
        sync2_info = "Sync-begin en sync-eind overlappen; handmatig invullen"
    stil1, stil1_info = zoek_stilste_periode(
        meting, max(0, (stomp or 2.5) + 0.6),
        (sync1[0] - 0.4) if sync1 else 8.0, duur=2.0
    )
    stil2, stil2_info = zoek_stilste_periode(
        meting, (sync2[1] + 0.5) if sync2 else max(0, duur - 6),
        duur - 0.2, duur=2.0
    )
    oefen_begin = sync1[1] + 0.35 if sync1 else None
    oefen_eind = sync2[0] - 0.35 if sync2 else None
    landing_piek, landing_info = eerste_landing_indicatie(
        meting, oefen_begin, oefen_eind
    )
    squats = None
    landingen = None
    if landing_piek is not None and oefen_begin is not None and oefen_eind is not None:
        scheiding = landing_piek - 2.0  # voortijdige grens als voorstel
        if scheiding > oefen_begin + 3 and scheiding < oefen_eind - 3:
            squats = (round(oefen_begin, 2), round(scheiding, 2))
            landingen = (round(scheiding, 2), round(oefen_eind, 2))
    rijen = []
    definitie = [
        ("stomp_imu", (stomp, stomp) if stomp is not None else None, stomp_info),
        ("stomp_video", None, "Video-stomp zelf controleren en als begin=eind in videotijd noteren."),
        ("stil_begin", stil1, stil1_info),
        ("sync_begin", sync1, sync1_info),
        ("squats", squats, "Voorlopige grens via grote piek. " + landing_info),
        ("landingen", landingen, "Voorlopige grens via grote piek. " + landing_info),
        ("sync_eind", sync2, sync2_info),
        ("stil_eind", stil2, stil2_info),
    ]
    for fase, tijden, toelichting in definitie:
        rijen.append({
            "conditie": conditie, "fase": fase,
            "begin_s": round(tijden[0], 2) if tijden else "",
            "eind_s": round(tijden[1], 2) if tijden else "",
            "bevestigd": "NEE",
            "opmerking": toelichting,
        })
    return rijen


def lees_bevestigde_tijdvakken(csv_pad, conditie):
    """Alleen expliciet goedgekeurde rijen toelaten. Geen automatische claims."""
    frame = pd.read_csv(csv_pad, dtype={"conditie": str, "fase": str,
                                        "bevestigd": str})
    periodes = {k: None for k in LEGE_TIJDVAKKEN[conditie]}
    for _, row in frame.loc[frame["conditie"] == conditie].iterrows():
        fase = str(row["fase"]).strip()
        if fase not in periodes or str(row["bevestigd"]).strip().upper() not in ("JA", "YES", "TRUE", "1"):
            continue
        try:
            begin, einde = float(row["begin_s"]), float(row["eind_s"])
        except (ValueError, TypeError):
            continue
        if fase in ("stomp_imu", "stomp_video"):
            periodes[fase] = begin
        elif 0 <= begin < einde:
            periodes[fase] = (begin, einde)
        else:
            print(f"WAARSCHUWING: ongeldig tijdvak {conditie}/{fase}: {begin}–{einde}")
    return periodes


def plot_auto_vakken(conditie, meting, rijen):
    """Kleine controlefiguur: getekende gebieden zijn uitdrukkelijk voorstellen."""
    plt.figure(figsize=(14, 4.5))
    ref = meting["gyro"]["femur_front"]
    tijd = lokale_tijd(ref)
    plt.plot(tijd, grootte(ref), label="femur_front gyro", linewidth=0.8)
    for rij in rijen:
        if rij["begin_s"] == "":
            continue
        begin, einde = float(rij["begin_s"]), float(rij["eind_s"])
        label = rij["fase"]
        if label == "stomp_imu":
            plt.axvline(begin, color="black", linewidth=1.5,
                        label="stomp kandidaat")
        elif label in ("sync_begin", "sync_eind", "squats", "landingen"):
            plt.axvspan(begin, einde, alpha=0.10,
                        label=f"VOORSTEL: {label}")
    plt.title(f"{conditie.capitalize()} wall-sit – automatische tijdvakken (controle verplicht)")
    plt.xlabel("IMU-tijd t.o.v. femur-front (s)")
    plt.ylabel("Gyroscoopgrootte (°/s)")
    plt.grid(alpha=0.2)
    plt.legend(loc="upper right", ncol=2, fontsize=8)
    sla_plot_op(f"{conditie}_00_tijdvakken_voorstel.png")


def analyse_een_deelnemer():
    UITVOERMAP.mkdir(parents=True, exist_ok=True)
    data = {}
    metadata = []
    for conditie, mapnaam in CONDITIES.items():
        data[conditie], rij = lees_meting(conditie, mapnaam)
        metadata.extend(rij)
        plot_overzicht(conditie, data[conditie])
        plot_begin_en_eind(conditie, data[conditie])

    pd.DataFrame(metadata).to_csv(UITVOERMAP / "01_bestandscontrole.csv", index=False)
    print(f"\nGrafieken en CSV-overzicht opgeslagen in: {UITVOERMAP}")
    print("\nLET OP: de stomp is rond 2 s na START VAN HET PROTOCOL,"
          " niet noodzakelijk rond 2 s op de videotijdlijn."
          " Gebruik de geverifieerde video- en IMU-tijden.")

    voorstellen_pad = UITVOERMAP / "00_tijdvakken_controleren.csv"
    if not voorstellen_pad.exists():
        voorgesteld = []
        for conditie in CONDITIES:
            rijen = maak_voorstellen(conditie, data[conditie])
            voorgesteld.extend(rijen)
            plot_auto_vakken(conditie, data[conditie], rijen)
        pd.DataFrame(voorgesteld).to_csv(voorstellen_pad, index=False)
        print(f"\nVOORSTELLEN GEMAAKT: {voorstellen_pad}")
        print("Controleer grafieken en video; pas grenzen aan en zet bevestigd=JA.")
        print("Voer daarna dit script opnieuw uit. Voorstellen worden niet overschreven.")
    else:
        print(f"\nBestaand tijdvakkenbestand behouden: {voorstellen_pad}")
    bevestigde_vakken = {c: lees_bevestigde_tijdvakken(voorstellen_pad, c)
                        for c in CONDITIES}

    checks = []
    bewegingen = []
    for conditie in CONDITIES:
        periodes = bevestigde_vakken[conditie]
        if periodes["sync_begin"] is None:
            print(f"\n{conditie}: sync_begin nog niet GOEDGEKEURD. "
                  "Daarom alleen voorstellen/grafieken; geen anatomische hoekanalyse.")
            continue
        gesync = synchroniseer(conditie, data[conditie], periodes)
        orientaties = plot_sensororientaties(conditie, gesync, periodes)
        controleer_femur_3d_uitlijning(conditie, gesync, periodes, orientaties)
        if periodes["stil_begin"] is not None:
            checks.extend(controleer_stilstand(conditie, gesync,
                                               periodes["stil_begin"]))
        if periodes["stil_eind"] is not None:
            controles_eind = controleer_stilstand(
                conditie + "_eind", gesync, periodes["stil_eind"]
            )
            checks.extend(controles_eind)
        bewegingen.extend(samenvatting_beweging(conditie, gesync, periodes))

        if periodes["stomp_imu"] is not None and periodes["stomp_video"] is not None:
            # VIDEO-tijd = IMU-tijd + verschuiving (alleen indien impact matcht).
            verschil = periodes["stomp_video"] - periodes["stomp_imu"]
            print(f"{conditie}: voorlopige video–IMU-tijdverschuiving "
                  f"{verschil:+.2f} s (videotijd minus IMU-tijd).")
            print("Controleer of de stomp in beide opnames dezelfde gebeurtenis is. ")
        elif periodes["stomp_imu"] is not None:
            print(f"{conditie}: stomp in IMU-data gevonden; videotijd nog invullen.")

    if checks:
        pd.DataFrame(checks).round(4).to_csv(
            UITVOERMAP / "02_stilstand_biascontrole.csv", index=False
        )
    if bewegingen:
        tabel = pd.DataFrame(bewegingen)
        tabel.round(4).to_csv(UITVOERMAP / "03_squat_landing_vergelijking.csv", index=False)
        print("\n=== EXPLORATIEVE BEWEGINGSINTENSITEIT – VOOR/NA ===")
        print(tabel.round(2).to_string(index=False))
        print("Let op: dit zijn GYROSCOOPGROOTTEN, geen varus-valgushoeken.")

    print("\nKlaar. Synchronisatie, bewegingsdetectie, voorlopige sensorfusie"
          " en femur-montage-uitlijning verwerkt; GEEN anatomische varus-valgushoeken.")


def main():
    global BASISMAP, UITVOERMAP
    if not HOOFDMAP.is_dir():
        raise FileNotFoundError(f"Hoofdmap niet gevonden: {HOOFDMAP}")
    deelnemers = sorted(
        p for p in HOOFDMAP.iterdir()
        if p.is_dir() and p.name.startswith("test_")
        and all((p / mapnaam).is_dir() for mapnaam in CONDITIES.values())
    )
    if not deelnemers:
        raise FileNotFoundError(
            f"Geen test_*-mappen met beide condities gevonden in {HOOFDMAP}"
        )
    print(f"\n{len(deelnemers)} proefpersoonmappen gevonden: " +
          ", ".join(p.name for p in deelnemers))
    for persoon in deelnemers:
        BASISMAP = persoon
        UITVOERMAP = BASISMAP / "analyse_resultaten"
        print("\n" + "=" * 70)
        print("PROEFPERSOON:", persoon.name)
        print("=" * 70)
        try:
            analyse_een_deelnemer()
        except (ValueError, FileNotFoundError) as fout:
            print(f"FOUT BIJ {persoon.name}: {fout}")
            print("Andere proefpersonen worden wel verder verwerkt.")


if __name__ == "__main__":
    main()
