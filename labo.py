"""Laboratoire de l'agent fictif : teste sur le passé la charte en vigueur et les variantes proposées.

Usage : python3 labo.py reglages.json propositions.json sortie.json
  reglages.json     : lignes de l'onglet Réglages (A1:C40), telles que lues dans le Sheet
  propositions.json : lignes de l'onglet Propositions (A1:J200), titres compris ; sont testées les propositions « À tester »,
                      puis les « Testée » dont la règle d'adoption est remplie et que l'agent n'a pas encore tranchées
Écrit sortie.json : {"effacer": [plages], "ecritures": [{"plage", "valeurs"}], "resume": texte},
à appliquer dans cet ordre : effacer les plages, puis chaque écriture.
"""
import json
import sys

import numpy as np
import pandas as pd

from moteur import ACTIONS, ETF, REFERENCE, SOURCE, appliquer_modifs, charger_univers, lire_reglages
from test_charte import mesures, preparer, simuler

DEBUT_DONNEES, DEBUT, COUPURE = '2015-01-01', '2016-01-04', '2022-01-01'
MAX_PROPOSITIONS = 8
N_MIN_CONTROLE = 100
TIRAGES = 5  # 1 simulation sur les cours réels + 4 sur des cours perturbés d'un millionième (hasard du chemin)
CLES_SIGNAUX = ('ma_court', 'ma_long', 'atr_n', 'perf_n', 'rs_min', 'ext_max_atr', 'achats', 'ventes', 'regime_achats', 'regime_ventes',
                'repli_achats', 'repli_ventes', 'regime_repli', 'repli_ma', 'repli_rsi_n', 'repli_rsi_achat', 'repli_rsi_vente', 'repli_sortie_ma')
LIGNES_CONFIG = 26  # lignes 5 à 30 : titres et jusqu'à 25 configurations (famille, sens, classe, régime)
LARGEUR = 14


def fr(x, d=2):
    if x is None or not np.isfinite(x):
        return ''
    return f'{x:,.{d}f}'.replace(',', chr(0x202F)).replace('.', ',')


def pct(x, d=1, signe=False):
    if x is None or not np.isfinite(x):
        return ''
    return ('+' if signe and x > 0 else '') + fr(100 * x, d) + ' %'


def sgn(x, d=2):
    if x is None or not np.isfinite(x):
        return ''
    return ('+' if x > 0 else '') + fr(x, d)


def texte(v):
    # Google Sheets lirait « +0,05 » comme une formule : l'apostrophe en tête le garde en texte
    v = '' if v is None else str(v)
    return "'" + v if v.startswith(('+', '=')) else v


def ligne(*v):
    v = [texte(x) for x in v]
    return (v + [''] * LARGEUR)[:LARGEUR]


def norm(s):
    t = str(s if s is not None else '').strip().lower()
    for a, b in (('à', 'a'), ('é', 'e'), ('è', 'e'), ('ê', 'e')):
        t = t.replace(a, b)
    return ' '.join(t.split())


def lire_propositions(lignes):
    if not lignes:
        return []
    tete = [norm(c) for c in lignes[0]]

    def col(nom):
        for i, c in enumerate(tete):
            if c.startswith(nom):
                return i
        raise ValueError(f"colonne « {nom} » introuvable dans l'onglet Propositions")

    i_id, i_desc, i_mod, i_stat = col('id'), col('description'), col('modifications'), col('statut')
    i_adop = next((i for i, c in enumerate(tete) if c.startswith('regle')), None)
    a_tester, a_revoir = [], []
    for k, l in enumerate(lignes[1:], start=2):
        def cell(i):
            return l[i] if i is not None and i < len(l) else ''
        if not str(cell(i_id)).strip():
            continue
        prop = dict(ligne=k, id=str(cell(i_id)).strip(), description=str(cell(i_desc)).strip(), modifs=str(cell(i_mod)).strip())
        statut = norm(cell(i_stat))
        if statut == 'a tester':
            a_tester.append(prop)
        elif statut == 'testee' and norm(cell(i_adop)).startswith('remplie'):
            a_revoir.append(prop)  # règle remplie mais pas encore tranchée par l'agent : retestée chaque semaine sur les cours à jour
    choix = (a_tester + a_revoir[::-1])[:MAX_PROPOSITIONS]  # d'abord les nouvelles, puis les plus récentes
    return sorted(choix, key=lambda x: x['ligne'])


def jeux_de_cours(donnees):
    """Cours réels, puis cours perturbés d'un millionième (même facteur pour toute la séance : l'ordre des prix est gardé)."""
    jeux = [donnees]
    for k in range(1, TIRAGES):
        rng = np.random.default_rng(1000 + k)
        jeu = {}
        for s, df in donnees.items():
            f = 1 + 1e-6 * rng.standard_normal(len(df))
            d2 = df.copy()
            for c in ('open', 'high', 'low', 'close'):
                d2[c] = df[c].values * f
            jeu[s] = d2
        jeux.append(jeu)
    return jeux


CHAMPS = ('esperance_R', 'rendement_annuel', 'perte_max', 'positions', 'positions_par_mois', 'sharpe')


def evaluer(cache, jeux, p, fin):
    """Mesures médianes des tirages, avec le minimum et le maximum ; les positions du tirage sur cours réels."""
    cle = tuple(p[k] for k in CLES_SIGNAUX)
    tirages = {'complet': [], 'reglage': [], 'controle': []}
    trades_reels = None
    for k, jeu in enumerate(jeux):
        if (cle, k) in cache:
            tables, reg, cal = cache[(cle, k)]
        else:
            tables, reg, cal = preparer(jeu, p)
            if cle == cache.get('reference'):  # seuls les signaux de la charte en vigueur restent en mémoire
                cache[(cle, k)] = (tables, reg, cal)
        for nom, (d, f) in {'complet': (DEBUT, fin), 'reglage': (DEBUT, '2021-12-31'), 'controle': (COUPURE, fin)}.items():
            tr, cb, _ = simuler(tables, reg, cal, p, d, f)
            tirages[nom].append(mesures(tr, cb))
            if k == 0 and nom == 'complet':
                trades_reels = tr
    res = {}
    for nom, liste in tirages.items():
        m = {}
        for c in CHAMPS:
            vals = np.array([x.get(c, np.nan) for x in liste], dtype=float)
            m[c] = float(np.nanmedian(vals)) if np.isfinite(vals).any() else np.nan
            m[c + '_min'] = float(np.nanmin(vals)) if np.isfinite(vals).any() else np.nan
            m[c + '_max'] = float(np.nanmax(vals)) if np.isfinite(vals).any() else np.nan
        m['positions'] = int(round(m['positions'])) if np.isfinite(m['positions']) else 0
        res[nom] = m
    res['complet']['trades'] = trades_reels
    return res


def esp(m):
    return m.get('esperance_R', np.nan)


def verdict(ref, var):
    """Règle d'adoption, au-delà du hasard du chemin : la médiane de la variante bat la meilleure simulation de la charte."""
    r, v = ref['controle'], var['controle']
    raisons = []
    if not esp(v) > r['esperance_R_max']:
        raisons.append(f"espérance depuis 2022 {sgn(esp(v))} R, la charte va jusqu'à {sgn(r['esperance_R_max'])} R")
    if not v['rendement_annuel'] > r['rendement_annuel_max']:
        raisons.append(f"rendement depuis 2022 {pct(v['rendement_annuel'], 1, True)}, la charte va jusqu'à {pct(r['rendement_annuel_max'], 1, True)}")
    if v['perte_max'] < r['perte_max']:
        raisons.append(f"perte maximale depuis 2022 {pct(v['perte_max'])} contre {pct(r['perte_max'])}")
    if v['positions'] < N_MIN_CONTROLE:
        raisons.append(f"{v['positions']} positions depuis 2022, il en faut {N_MIN_CONTROLE}")
    return ('Remplie', '') if not raisons else ('Non remplie', ' ; '.join(raisons))


def mesures_ligne(res):
    c, r, k = res['complet'], res['reglage'], res['controle']
    return [fr(c['positions_par_mois'], 1), sgn(esp(c)), sgn(esp(r)), sgn(esp(k)), pct(c['rendement_annuel'], 1, True),
            pct(k['rendement_annuel'], 1, True), fr(c['sharpe']), pct(c['perte_max']), pct(k['perte_max']), str(k['positions'])]


def libelle_sens(famille, sens):
    if famille == 'repli':
        return 'Achat sur repli' if sens == 'achat' else 'Vente sur rebond'
    return 'Achat' if sens == 'achat' else 'Vente à découvert'


def esperances(res, an):
    t = res['complet']['trades']
    rows = [ligne('Sens', 'Classe', 'Régime', f'Espérance 2016-{an} (R)', f'Positions 2016-{an}', 'Espérance depuis 2022 (R)', 'Positions depuis 2022')]
    if len(t):
        t = t.assign(recent=pd.to_datetime(t['entree_le']) >= pd.Timestamp(COUPURE))
        if 'famille' not in t:
            t = t.assign(famille='tendance')
        ordre_fam, ordre_sens, ordre_reg = {'tendance': 0, 'repli': 1}, {'achat': 0, 'vente à découvert': 1}, {'haussier': 0, 'neutre': 1, 'baissier': 2}
        groupes = sorted(t.groupby(['famille', 'sens', 'classe', 'regime']),
                         key=lambda g: (ordre_fam.get(g[0][0], 9), ordre_sens.get(g[0][1], 9), str(g[0][2]).lower() != 'action', ordre_reg.get(g[0][3], 9)))
        for (fam, sens, cl, rg), g in groupes:
            recents = g[g['recent']]
            rows.append(ligne(libelle_sens(fam, sens), 'Action' if str(cl).lower() == 'action' else 'ETF', rg,
                              sgn(float(g['R'].mean())), str(len(g)), sgn(float(recents['R'].mean())) if len(recents) else '', str(len(recents))))
    return rows[:LIGNES_CONFIG]


def main(f_reg, f_prop, f_sortie):
    version, p_ref = lire_reglages(json.load(open(f_reg, encoding='utf-8')))
    props = lire_propositions(json.load(open(f_prop, encoding='utf-8')) if f_prop else [])
    univers = [REFERENCE] + [s for s in ACTIONS + ETF if s != REFERENCE]
    donnees, erreurs = charger_univers(univers, debut=DEBUT_DONNEES, journal=None)
    if REFERENCE not in donnees or len(erreurs) > 10:
        raise RuntimeError(f'données incomplètes : {len(erreurs)} séries en erreur ({", ".join(sorted(erreurs)[:8])})')
    fin = donnees[REFERENCE].index[-1]
    jeux = jeux_de_cours(donnees)
    an = fin.year
    maintenant = pd.Timestamp.now(tz='Europe/Paris').strftime('%Y-%m-%d %H:%M')
    cache = {'reference': tuple(p_ref[k] for k in CLES_SIGNAUX)}
    ref = evaluer(cache, jeux, p_ref, fin)
    k_ref, r_ref = ref['controle'], ref['reglage']
    variantes, maj, n_ok = [], [], 0
    for pr in props:
        q, err = appliquer_modifs(p_ref, pr['modifs'])
        plage = f"'Propositions'!F{pr['ligne']}:I{pr['ligne']}"
        if err:
            maj.append(dict(plage=plage, valeurs=[ligne('Erreur', maintenant, err, '')[:4]]))
            continue
        res = evaluer(cache, jeux, q, fin)
        etat, pourquoi = verdict(ref, res)
        n_ok += etat == 'Remplie'
        variantes.append(ligne(pr['id'], pr['description'], pr['modifs'], *mesures_ligne(res), etat + (' : ' + pourquoi if pourquoi else '')))
        k, r2 = res['controle'], res['reglage']
        resume = (f"Depuis 2022 : espérance {sgn(esp(k))} R, rendement {pct(k['rendement_annuel'], 1, True)} par an, perte maximale "
                  f"{pct(k['perte_max'])}, {k['positions']} positions ; 2016-2021 : espérance {sgn(esp(r2))} R. Charte en vigueur : "
                  f"{sgn(esp(k_ref))} R, {pct(k_ref['rendement_annuel'], 1, True)}, {pct(k_ref['perte_max'])} ; 2016-2021 : {sgn(esp(r_ref))} R.")
        maj.append(dict(plage=plage, valeurs=[ligne('Testée', maintenant, resume, etat + (' : ' + pourquoi if pourquoi else ''))[:4]]))
    feuille = [
        ligne("Laboratoire de l'agent fictif : charte en vigueur et variantes proposées, testées sur le passé"),
        ligne('Calculé le', maintenant, "Cours jusqu'au", str(fin.date()), 'Charte testée', f'version {version}',
              'Univers', f'{len(donnees)} valeurs', 'Source', SOURCE),
        ligne("Règle d'adoption", f"Une variante ne peut remplacer la charte que si, depuis 2022, son espérance par position et son rendement "
                                  f"annuel dépassent ceux de la meilleure simulation de la charte, sa perte maximale n'est pas pire et elle compte "
                                  f"au moins {N_MIN_CONTROLE} positions."),
        ligne('Méthode', f"Chaque chiffre est la médiane de {TIRAGES} simulations : une sur les cours réels et {TIRAGES - 1} sur des cours "
                         f"perturbés d'un millionième. Un écart minuscule change quelques entrées et tout le chemin qui suit : la dispersion "
                         f"entre ces simulations mesure le hasard, qu'une variante doit dépasser."),
    ]
    conf = esperances(ref, an)
    feuille += conf + [ligne()] * (LIGNES_CONFIG - len(conf))
    feuille += [ligne(), ligne()]
    feuille.append(ligne('ID', 'Description', 'Modifications', 'Positions par mois', f'Espérance 2016-{an} (R)', 'Espérance 2016-2021 (R)',
                         'Espérance depuis 2022 (R)', f'Rendement annuel 2016-{an}', 'Rendement annuel depuis 2022', f'Ratio de Sharpe 2016-{an}',
                         f'Perte maximale 2016-{an}', 'Perte maximale depuis 2022', 'Positions depuis 2022', "Règle d'adoption"))
    feuille.append(ligne(f'Charte v{version}', 'Charte en vigueur (référence)', '', *mesures_ligne(ref), 'Référence'))
    feuille += variantes
    sortie = dict(
        effacer=["'Laboratoire'!A1:N60"],
        ecritures=[dict(plage=f"'Laboratoire'!A1:N{len(feuille)}", valeurs=feuille)] + maj,
        resume=(f"Charte v{version} testée sur les cours jusqu'au {fin.date()} ; {len(variantes)} variante(s) testée(s), "
                f"{n_ok} remplissant la règle d'adoption ; {len(maj) - len(variantes)} proposition(s) en erreur ; "
                f"{len(erreurs)} série(s) indisponible(s)."),
    )
    json.dump(sortie, open(f_sortie, 'w', encoding='utf-8'), ensure_ascii=False)
    print(sortie['resume'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else 'labo.json')
