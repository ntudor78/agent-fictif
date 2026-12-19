"""Scanner quotidien de l'agent fictif : signaux mécaniques de la charte en vigueur (familles tendance et repli) sur tout l'univers.

Usage : python3 scanner.py <valeur du compte en USD> <symboles détenus, séparés par des virgules> [sortie.json]
                          [reglages.json] [esperances.json]
reglages.json : lignes de l'onglet Réglages (charte en vigueur) ; sans lui, la charte v1.
esperances.json : lignes de 'Laboratoire'!A2:G31 (espérance passée de chaque configuration, pour la charte testée) ;
                  sans elles, le test v1.
Écrit un tableau prêt pour l'onglet « Candidats » (première ligne : titres).
"""
import json
import math
import sys

import pandas as pd

from moteur import (ACTIONS, ETF, PARAMS_V1, REFERENCE, charger_univers, classe, indicateurs, lire_reglages, nombre_fr, regime, signaux,
                    signaux_repli)

ESPERANCE_TEST = {  # test de la charte v1 du 15/12/2026 : (espérance R 2016-2026, positions, espérance R depuis 2022, positions)
    ('tendance', 1, 'action', 'baissier'): (0.11, 353, 0.03, 187),
    ('tendance', 1, 'action', 'haussier'): (0.13, 1456, 0.14, 634),
    ('tendance', 1, 'action', 'neutre'): (0.07, 252, -0.07, 123),
    ('tendance', 1, 'etf', 'baissier'): (0.18, 89, -0.16, 37),
    ('tendance', 1, 'etf', 'haussier'): (-0.05, 112, -0.26, 42),
    ('tendance', 1, 'etf', 'neutre'): (0.02, 28, -0.36, 14),
    ('tendance', -1, 'action', 'baissier'): (-0.27, 208, -0.25, 122),
    ('tendance', -1, 'action', 'neutre'): (-0.11, 216, 0.07, 104),
    ('tendance', -1, 'etf', 'baissier'): (0.09, 37, -0.41, 12),
    ('tendance', -1, 'etf', 'neutre'): (-0.48, 23, -0.47, 10),
}


TITRES = ['Date du signal', 'Rang', 'Symbole', 'Classe', 'Sens', 'Statut', 'Clôture (USD)', 'Moyenne 20 séances', 'Moyenne 50 séances',
          'ATR 14', "Écart à la moyenne 20 (ATR)", 'Performance 20 séances', 'Écart avec SPY (points)', 'Stop proposé', 'Objectif proposé',
          'Quantité au risque de la charte', 'Montant (USD)', 'Part du compte', 'Déjà en portefeuille', 'Régime du marché',
          'Test de la charte : espérance de cette configuration (sens, classe, régime)']


def fr(x, d=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return ''
    return f'{x:,.{d}f}'.replace(',', chr(0x202F)).replace('.', ',')  # espace fine comme séparateur des milliers


def pct(x, d=1):
    return '' if x is None or not math.isfinite(x) else fr(100 * x, d) + ' %'


def lire_esperances(lignes, version=None):
    """Lignes 'Laboratoire'!A2:G31 : renvoie {(famille, sens, classe, régime): (espérance, positions, depuis 2022, positions)},
    {} si le laboratoire a testé une autre version de la charte, None s'il n'y a pas de tableau."""
    if not lignes:
        return None
    teste = ''
    if lignes[0] and len(lignes[0]) > 5 and str(lignes[0][0]).strip().lower().startswith('calcul'):
        teste = str(lignes[0][5]).strip().lower().replace('version', '').strip()
    debut = next((i for i, l in enumerate(lignes) if l and str(l[0]).strip().lower() == 'sens'), None)
    if debut is None:
        return None
    if version is not None and teste and teste != str(version):
        return {}
    table = {}
    for l in lignes[debut + 1:]:
        l = list(l) + [''] * 7
        if not str(l[0]).strip():
            continue
        libelle = str(l[0]).strip().lower()
        famille = 'repli' if ('repli' in libelle or 'rebond' in libelle) else 'tendance'
        sens = 1 if libelle.startswith('achat') else -1
        cl = 'etf' if str(l[1]).strip().lower() == 'etf' else 'action'
        m1, n1, m2, n2 = (nombre_fr(x) for x in l[3:7])
        if m1 is None or n1 is None:
            continue
        table[(famille, sens, cl, str(l[2]).strip().lower())] = (m1, int(n1), m2, int(n2 or 0))
    return table or None


def preuve(famille, sens, cl, rg, table=None):
    v = (table if table is not None else ESPERANCE_TEST).get((famille, sens, cl, rg))
    if not v:
        return 'non testée'
    m1, n1, m2, n2 = v
    signe = lambda m: ('+' if m >= 0 else '') + fr(m)
    # le texte commence par une lettre : un « + » en tête serait lu comme une formule par Google Sheets
    txt = f'Sur 2016-2026 : {signe(m1)} R ({n1} positions)'
    if m2 is not None:
        txt += f' ; depuis 2022 : {signe(m2)} R ({n2} positions)'
    if n2 < 30:
        txt += ' ; échantillon faible'
    return txt


def scanner(valeur_compte, detenus, p=PARAMS_V1, debut=None, esperances=None):
    debut = debut or (pd.Timestamp.today() - pd.Timedelta(days=400)).strftime('%Y-%m-%d')
    donnees, erreurs = charger_univers([REFERENCE] + [s for s in ACTIONS + ETF if s != REFERENCE], debut=debut, journal=None)
    if REFERENCE not in donnees:
        raise RuntimeError('SPY indisponible : scanner impossible')
    ref = indicateurs(donnees[REFERENCE], p)
    reg = regime(ref)
    jour = ref.index[-1]
    lignes = []
    for s, df in donnees.items():
        ind = indicateurs(df, p)
        if ind.index[-1] != jour:
            erreurs[s] = f'dernière séance {ind.index[-1].date()}'
            continue
        sig, score, rs = signaux(ind, ref, reg, s, p)
        sig_r, score_r = signaux_repli(ind, ref, reg, s, p)
        x = ind.iloc[-1]
        sens, famille, statut, tri = int(sig.iloc[-1]), 'tendance', 'signal', float(score.iloc[-1])
        if sens == 0 and int(sig_r.iloc[-1]) != 0:
            sens, famille, tri = int(sig_r.iloc[-1]), 'repli', float(score_r.iloc[-1])
            statut = 'signal de repli' if sens > 0 else 'signal de rebond'
        if sens == 0:
            # presque : tendance et force relative remplies, mais trop loin de la moyenne 20 séances (jusqu'à 4 ATR)
            p2 = dict(p, ext_max_atr=4.0)
            sig2, _, _ = signaux(ind, ref, reg, s, p2)
            sens = int(sig2.iloc[-1])
            if sens == 0:
                continue
            statut = 'à surveiller : trop étiré'
        c, atr = float(x['close']), float(x['atr'])
        ecart = (c - float(x['ma_c'])) / atr
        if famille == 'repli':
            dist = p['repli_stop_atr'] * atr
            objectif = float(x['ma_s'])  # sortie prévue : la clôture qui repasse la moyenne courte (valeur du jour)
        else:
            dist = p['stop_atr'] * atr
            objectif = c + sens * p['objectif_atr'] * atr if p['objectif_atr'] > 0 else None
        stop = c - sens * dist
        qte = math.floor(p['risque_position'] * valeur_compte / dist)
        plafond = (p['plafond_etf'] if classe(s) == 'etf' else p['plafond_action']) * valeur_compte
        qte = min(qte, math.floor(plafond / c))
        lignes.append(dict(s=s, sens=sens, famille=famille, statut=statut, score=tri, c=c, ma_c=float(x['ma_c']), ma_l=float(x['ma_l']),
                           atr=atr, ecart=ecart, perf=float(x['perf']), rs=float(rs.iloc[-1]), stop=stop, objectif=objectif, qte=qte))
    ordre = {'signal': 0, 'signal de repli': 1, 'signal de rebond': 1}
    tri = lambda r: (ordre.get(r['statut'], 2), -r['score'])
    lignes.sort(key=tri)
    # au plus 40 lignes de la famille tendance (signaux puis valeurs à surveiller) et 20 de la famille repli
    retenues = sorted([r for r in lignes if r['famille'] == 'tendance'][:40] + [r for r in lignes if r['famille'] == 'repli'][:20], key=tri)
    table = [TITRES]
    for k, r in enumerate(retenues, start=1):
        montant = r['qte'] * r['c']
        table.append([jour.strftime('%Y-%m-%d'), k, r['s'], 'ETF' if classe(r['s']) == 'etf' else 'Action',
                      'Achat' if r['sens'] > 0 else 'Vente à découvert', r['statut'], fr(r['c']), fr(r['ma_c']), fr(r['ma_l']), fr(r['atr']),
                      fr(r['ecart'], 1), pct(r['perf']), fr(100 * r['rs'], 1), fr(r['stop']), fr(r['objectif']), r['qte'], fr(montant, 0),
                      pct(montant / valeur_compte), 'oui' if r['s'] in detenus else 'non', reg.iloc[-1],
                      preuve(r['famille'], r['sens'], classe(r['s']), reg.iloc[-1], esperances)])
    if len(table) == 1:
        table.append([jour.strftime('%Y-%m-%d'), '', '', '', '', 'aucun signal ce jour', '', '', '', '', '', '', '', '', '', '', '', '', '', reg.iloc[-1], ''])
    return table, erreurs, jour, reg.iloc[-1]


if __name__ == '__main__':
    valeur = float(sys.argv[1]) if len(sys.argv) > 1 else 100_000.0
    detenus = set(filter(None, (sys.argv[2] if len(sys.argv) > 2 else '').split(',')))
    sortie = sys.argv[3] if len(sys.argv) > 3 else 'candidats.json'
    version, params = '1', PARAMS_V1
    if len(sys.argv) > 4:
        version, params = lire_reglages(json.load(open(sys.argv[4], encoding='utf-8')))
    esperances = lire_esperances(json.load(open(sys.argv[5], encoding='utf-8')), version) if len(sys.argv) > 5 else None
    if esperances is None and version != '1':
        esperances = {}  # charte révisée sans tableau du laboratoire : configurations non testées
    source = 'laboratoire' if esperances else 'test du 15/12/2026 (charte v1)' if esperances is None else 'aucune'
    table, erreurs, jour, rg = scanner(valeur, detenus, params, esperances=esperances)
    json.dump({'table': table, 'erreurs': erreurs, 'seance': str(jour.date()), 'regime': rg, 'version': version,
               'esperances': source}, open(sortie, 'w'), ensure_ascii=False)
    nb = sum(1 for r in table[1:] if r[5] == 'signal')
    nb_r = sum(1 for r in table[1:] if str(r[5]).startswith('signal de '))
    nb_s = sum(1 for r in table[1:] if str(r[5]).startswith('à surveiller'))
    print(f'Séance du {jour.date()}, charte v{version} : régime {rg}, {nb} signaux de tendance, {nb_r} de repli ou de rebond, '
          f'{nb_s} à surveiller, {len(erreurs)} séries en erreur ; espérances : {source}')
