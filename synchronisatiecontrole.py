r"""IK WEET KNIE – synchronisatiecontrole van IMU-metingen bij test_2.

Doel: verifiëren of de grote begin/eind-offset in de nameting wordt
ondersteund door afzonderlijke hip-flexion-pieken en squatvensters.

Dit is ALLEEN een diagnose: het script verandert geen bestaande data,
geen tijdvakken, en geen synchronisatiemodellen in stap 11.

Gebruik vanuit de projectmap:
    python .\synchronisatiecontrole.py
    python .\synchronisatiecontrole.py --deelnemer test_2

Vereisten: numpy, pandas, matplotlib, scipy, naast het bestaande
'auto_analyse_wallsit_compleet_stap11.py'.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

import analyse as knie
GRID_S = 0.01  # resolutie van deze audit is ~10 ms, niet sub-ms!


def uitlijnen(ref: pd.DataFrame, doel: pd.DataFrame, periode, centrum,
              straal=0.15, stap=GRID_S):
    """Zoek de offset rondom een startwaarde op een korte tijdperiode.

    Offset definitie: signal_doe(t + delta) ~ signal_ref(t).
    """
    t_ref = knie.lokale_tijd(ref)
    t_doel = knie.lokale_tijd(doel)
    n_ref = knie.grootte(ref)
    n_doel = knie.grootte(doel)
    tijden = np.arange(periode[0], periode[1], GRID_S)
    if len(tijden) < 20:
        return np.nan, np.nan
    ref_i = np.interp(tijden, t_ref, n_ref, left=np.nan, right=np.nan)
    deltas = centrum + np.arange(-straal, straal + stap / 2, stap)
    beste_delta, beste_score = np.nan, -np.inf
    for delta in deltas:
        doel_i = np.interp(tijden + delta, t_doel, n_doel,
                           left=np.nan, right=np.nan)
        ok = np.isfinite(ref_i) & np.isfinite(doel_i)
        if ok.sum() < 15:
            continue
        x, y = ref_i[ok], doel_i[ok]
        if np.std(x) < 3 or np.std(y) < 3:
            continue
        corr = float(np.corrcoef(x, y)[0, 1])
        if np.isfinite(corr) and corr > beste_score:
            beste_delta, beste_score = float(delta), corr
    if not np.isfinite(beste_delta):
        return np.nan, np.nan
    return round(beste_delta / GRID_S) * GRID_S, beste_score


def vind_hipflex_pieken(ref: pd.DataFrame, periode):
    """Selecteer tot 12 uitgesproken bewegingspieken voor lokale checks."""
    t = knie.lokale_tijd(ref)
    mask = (t >= periode[0] + 0.20) & (t <= periode[1] - 0.20)
    if mask.sum() < 50:
        return np.array([])
    tt = t[mask]
    y = gaussian_filter1d(knie.grootte(ref)[mask], sigma=2)
    dt = np.median(np.diff(tt))
    minafstand = max(1, int(0.37 / dt))
    threshold = max(55, float(np.percentile(y, 30) + 35))
    pk, props = find_peaks(y, height=threshold, prominence=35,
                           distance=minafstand)
    if len(pk) > 12:
        keep = np.argsort(props['prominences'])[-12:]
        pk = pk[keep]
    return np.sort(tt[pk])


def tijdstempels_info(df: pd.DataFrame):
    dt = np.diff(df['timestamp'].to_numpy(dtype=float))
    if len(dt) < 10:
        return {'median_dt_ms': np.nan, 'max_dt_ms': np.nan, 'gaten_gt2x': 0}
    median = float(np.median(dt))
    return {'median_dt_ms': median, 'max_dt_ms': float(np.max(dt)),
            'gaten_gt2x': int(np.sum(dt > 2.0 * median))}


def maak_metingen(meting, periodes, conditie, sens, verslag):
    ref = meting['gyro']['femur_front']
    doel = meting['gyro'][sens]
    begin, eind = periodes['sync_begin'], periodes['sync_eind']
    if begin is None or eind is None:
        raise ValueError(f'{conditie}: sync_begin en sync_eind moeten bevestigd zijn.')
    ab, cb = knie.schat_offset(ref, doel, begin)
    ae, ce = knie.schat_offset(ref, doel, eind)
    tb, te = np.mean(begin), np.mean(eind)
    helling = (ae - ab) / (te - tb)
    rijalg = dict(conditie=conditie, sensor=sens,
                  activiteit='bloksync', venster='begin_blok',
                  centrum_s=tb, offset_s=ab, correlatie=cb,
                  methode='stap11_blok', kwaliteit='referentie')
    verslag.append(rijalg)
    verslag.append(dict(conditie=conditie, sensor=sens,
                  activiteit='bloksync', venster='eind_blok',
                  centrum_s=te, offset_s=ae, correlatie=ce,
                  methode='stap11_blok', kwaliteit='referentie'))
    for naam, vak, anker in [('begin', begin, ab), ('eind', eind, ae)]:
        pieken = vind_hipflex_pieken(ref, vak)
        print(f'  {sens:15s} {naam:5s}: {len(pieken)} hip-flexion-pieken gevonden')
        for k, peak in enumerate(pieken, 1):
            # Klein venster rond iedere piek: controle op beweging uit dezelfde opname.
            win = (max(vak[0], peak - 0.24), min(vak[1], peak + 0.24))
            local, score = uitlijnen(ref, doel, win, anker, 0.12)
            status = 'bruikbaar' if np.isfinite(score) and score >= 0.80 else 'twijfelachtig'
            verslag.append(dict(conditie=conditie, sensor=sens,
                 activiteit=f'hipflex_{naam}', venster=f'piek_{k}',
                 centrum_s=float(peak), offset_s=local, correlatie=score,
                 methode='lokale_piek', kwaliteit=status))
    if periodes['squats'] is not None:
        start, stop = periodes['squats']
        n = 5
        # Gelijk verdeelde controlevakken i.p.v. de mogelijk foutieve
        # automatisch herkende squatrepetities (in test_2/na waren het er 4).
        for k, (l, r) in enumerate(zip(np.linspace(start, stop, n+1)[:-1],
                                       np.linspace(start, stop, n+1)[1:]), 1):
            margin = min(.15, (r - l) * .1)
            win = (l + margin, r - margin)
            pred = ab + helling * (np.mean(win) - tb)
            local, score = uitlijnen(ref, doel, win, pred, 0.12)
            status = 'bruikbaar' if np.isfinite(score) and score >= 0.80 else 'twijfelachtig'
            verslag.append(dict(conditie=conditie, sensor=sens,
                activiteit='squats', venster=f'controle_{k}',
                centrum_s=float(np.mean(win)), offset_s=local,
                correlatie=score, methode='lokale_controle', kwaliteit=status))
    return (tb, te, ab, ae, cb, ce)


def plot_conditie(out, conditie, tabel, model):
    fig, axs = plt.subplots(2, 1, figsize=(12.2, 7.5), sharex=True)
    for j, sens in enumerate(['femur_lateraal', 'tibia']):
        ax = axs[j]
        gegevens = tabel[(tabel['conditie'] == conditie) & (tabel['sensor'] == sens)]
        if sens not in model:
            continue
        tb, te, ab, ae, cb, ce = model[sens]
        xx = np.linspace(tb, te, 100)
        ax.plot(xx, 1000*(ab + (ae-ab)*(xx-tb)/(te-tb)), '--',
                color='gray', label='Lineaire correctie uit eerste en laatste blok')
        for activiteit, marker, color in [('hipflex_begin', 'o', '#2266aa'),
                                           ('squats', 's', '#ba7d12'),
                                           ('hipflex_eind', 'D', '#1d8a66')]:
            d = gegevens[(gegevens['activiteit'] == activiteit) &
                          (gegevens['kwaliteit'] == 'bruikbaar')]
            if not d.empty:
                ax.scatter(d['centrum_s'], 1000*d['offset_s'],
                           color=color, marker=marker, s=35, label=activiteit)
            bad = gegevens[(gegevens['activiteit'] == activiteit) &
                            (gegevens['kwaliteit'] == 'twijfelachtig')]
            if not bad.empty:
                ax.scatter(bad['centrum_s'], 1000*bad['offset_s'],
                           color=color, marker='x', s=45, alpha=.5)
        ax.scatter([tb, te], [1000*ab,1000*ae], color='black', s=50,
                   marker='*', label='Blokschatting (stap 11)', zorder=5)
        ax.axhline(0, color='#aaa', lw=.8)
        ax.set_ylabel('Offset t.o.v. femur front (ms)')
        ax.set_title(sens)
        ax.grid(alpha=.22)
        ax.legend(loc='best', fontsize=8)
    axs[-1].set_xlabel('IMU-tijd (s)')
    fig.suptitle(f'Test synchronisatie {conditie.upper()} – aanvullende deelvensters\n'
                 f'Kruisjes: correlatie <0.80 (niet betrouwbaar). '\
                 f'Geen validatie van anatomische kniehoeken.')
    fig.tight_layout()
    fig.savefig(out / f'{conditie}_15_offsetcontrole.png', dpi=170)
    plt.close(fig)


def run(deelnemer: str, hoofdmap: Path):
    persoon = hoofdmap / deelnemer
    if not persoon.is_dir():
        raise FileNotFoundError(f'Proefpersoonmap niet gevonden: {persoon}')
    tijdvakbestand = persoon / 'analyse_resultaten' / '00_tijdvakken_controleren.csv'
    if not tijdvakbestand.is_file():
        raise FileNotFoundError(f'Bevestigd tijdvakkenbestand ontbreekt: {tijdvakbestand}')
    uit = persoon / 'analyse_resultaten' / '15_synchronisatie_audit'
    uit.mkdir(parents=True, exist_ok=True)
    knie.BASISMAP = persoon
    model_per_conditie = {}
    metingen = []
    overzicht = []
    for conditie, mapnaam in knie.CONDITIES.items():
        print('\n' + '='*68)
        print(f'PROEFPERSOON {deelnemer} – {conditie.upper()} – SYNCHRONISATIECONTROLE')
        print('='*68)
        periodes = knie.lees_bevestigde_tijdvakken(tijdvakbestand, conditie)
        meting, _ = knie.lees_meting(conditie, mapnaam)
        model_per_conditie[conditie] = {}
        for sens in ('femur_lateraal', 'tibia'):
            blok = maak_metingen(meting, periodes, conditie, sens, metingen)
            model_per_conditie[conditie][sens] = blok
            tb, te, ab, ae, cb, ce = blok
            info = tijdstempels_info(meting['gyro'][sens])
            overzicht.append(dict(conditie=conditie, sensor=sens,
                  begin_offset_ms=round(ab*1000), eind_offset_ms=round(ae*1000),
                  offset_verandering_ms=round((ae-ab)*1000),
                  geschatte_drift_ms_per_s=round(1000*(ae-ab)/(te-tb), 2),
                  corr_begin=round(cb, 4), corr_eind=round(ce,4), **info))
            print(f'  {sens:15s}: blok begin {ab*1000:+.0f} ms, '
                  f'eind {ae*1000:+.0f} ms, verschil {(ae-ab)*1000:+.0f} ms')
        print('  NB: een verschil tussen blokken kan echte drift of '
              'een onjuiste match van bewegingspieken zijn.')

    tabel = pd.DataFrame(metingen)
    samenvatting = pd.DataFrame(overzicht)
    tabel.to_csv(uit / '15_offsetmetingen.csv', index=False)
    samenvatting.to_csv(uit / '15_samenvatting.csv', index=False)
    for conditie in knie.CONDITIES:
        plot_conditie(uit, conditie, tabel, model_per_conditie[conditie])

    print('\n=== SCHAAL EN INTERPRETATIE ===')
    for _, rij in samenvatting.iterrows():
        c, s = rij['conditie'], rij['sensor']
        d = tabel[(tabel['conditie']==c) & (tabel['sensor']==s) &
                  (tabel['methode']=='lokale_piek') &
                  (tabel['kwaliteit']=='bruikbaar')]
        bs = d[d['activiteit']=='hipflex_begin']['offset_s']
        es = d[d['activiteit']=='hipflex_eind']['offset_s']
        print(f"{c:5s} {s:15s}: lokale pieken begin {len(bs)}, eind {len(es)}; "
              f"mediane offset "
              f"{(1000*bs.median() if not bs.empty else np.nan):+.0f}/"
              f"{(1000*es.median() if not es.empty else np.nan):+.0f} ms; "
              f"gaten >2x sampletijd {int(rij['gaten_gt2x'])}")
    print('\nDe lokale pieken zijn aanvullende controles, geen absolute klok-'
          'referentie. Vooral grote verschillen in de tussentijd en slechte '
          'correlaties zijn reden om de automatische driftcorrectie te herzien.')
    print(f'\nResultaten: {uit}')
    print('LET OP: geen bestaande code, meetdata of tijdvakken gewijzigd.')


def main():
    p = argparse.ArgumentParser(description='Controleer de synchronisatie van IMU-sensoren')
    p.add_argument('--deelnemer', default='test_2')
    p.add_argument('--hoofdmap', type=Path, default=Path(__file__).resolve().parent / 'Loop experiment')
    a = p.parse_args()
    try:
        run(a.deelnemer, a.hoofdmap)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f'FOUT: {e}', file=sys.stderr)
        sys.exit(1)

if __name__ == '__main__':
    main()
