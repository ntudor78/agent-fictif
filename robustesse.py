"""Robustesse des propositions du laboratoire : ce qui reste d'une bonne simulation une fois retirés la chance et les biais.

Usage : python3 robustesse.py reglages.json propositions.json sortie.json
  mêmes entrées que labo.py (à lancer après lui, dans le même dossier : les cours déjà téléchargés servent)
Écrit sortie.json : {"effacer": [plages], "ecritures": [{"plage", "valeurs"}], "resume": texte}, comme labo.py.

Ce tableau informe la revue du samedi ; il ne change pas la règle d'adoption, calculée par labo.py. Pour chaque proposition :
  1. espérance par position, avec un intervalle à 90 % (mois tirés au hasard par blocs de 6 : les positions d'un même mois se ressemblent) ;
  2. avance sur le hasard : mêmes dates, mêmes sens, mêmes classes et mêmes sorties, mais titres tirés au sort. Elle retire la hausse
     générale du marché et le biais de l'univers, choisi aujourd'hui parmi les sociétés qui ont réussi ;
  3. avance sur la charte et sur SPY, mois par mois, et probabilité qu'elle soit réelle ;
  4. réglages voisins : une bonne règle le reste quand on bouge un peu ses réglages ; un pic isolé est un hasard de l'ajustement ;
  5. coûts doublés ;
  6. ce que 30 positions peuvent montrer : moyenne sous laquelle une série de 30 ne tombe que dans 5 % des cas si la règle marche.
Un test commun à toutes les propositions corrige le fait d'en avoir essayé plusieurs et de regarder la meilleure.
"""
import json
import math
import multiprocessing as mp
import sys

import numpy as np
import pandas as pd

from labo import CLES_SIGNAUX, COUPURE, DEBUT, DEBUT_DONNEES, esp, fr, jeux_de_cours, norm, pct, sgn, texte
from moteur import ACTIONS, ETF, REFERENCE, appliquer_modifs, charger_univers, lire_reglages
from test_charte import mesures, panneaux, preparer, simuler_panneaux

TIRAGES_HASARD = 60
REECHANTILLONS = 4000
BLOC = 6            # mois
SERIE = 30          # positions
LARGEUR = 17
PAS = dict(ma_court=2, ma_long=5, perf_n=2, rs_min=0.01, ext_max_atr=0.25, stop_atr=0.15, objectif_atr=0.3, be_atr=0.15, duree_max=2,
           suiveur_atr=0.3, repli_rsi_achat=2.0, repli_stop_atr=0.25, repli_duree_max=1, repli_ma=20)

JEUX, FIN = [], None  # remplis avant la création des processus, qui en héritent


def ligne(*v):
    v = [texte(x) for x in v]
    return (v + [''] * LARGEUR)[:LARGEUR]


def lire_toutes(lignes):
    """Toutes les propositions dont les modifications sont lisibles, rejetées comprises : elles ont fait partie de la recherche."""
    if not lignes:
        return []
    tete = [norm(c) for c in lignes[0]]
    col = {nom: next((i for i, c in enumerate(tete) if c.startswith(nom)), None) for nom in ('id', 'description', 'modifications', 'statut')}
    props = []
    for l in lignes[1:]:
        v = {k: (str(l[i]).strip() if i is not None and i < len(l) else '') for k, i in col.items()}
        if v['id'] and v['modifications'] and norm(v['statut']) != 'erreur':
            props.append(v)
    return props


def rendements_mensuels(courbe, capital=100_000.0):
    veille = courbe.index[0] - pd.offsets.MonthEnd(1)  # le capital de départ compte pour la fin du mois précédent
    return pd.concat([pd.Series([capital], index=[veille]), courbe]).resample('ME').last().pct_change().iloc[1:]


def par_mois(trades, mois):
    """Somme des résultats en R et nombre de positions, par mois d'entrée."""
    g = trades.groupby(pd.to_datetime(trades['entree_le']).dt.to_period('M'))['R'].agg(['sum', 'count']).reindex(mois, fill_value=0)
    return g['sum'].values.astype(float), g['count'].values.astype(float)


def melanger(M, rng):
    """Mêmes signaux jour par jour (nombre, sens, classe, scores), donnés à des titres tirés au sort parmi ceux qui cotent."""
    N = dict(M, **{k: M[k].copy() for k in ('S', 'SC', 'SR', 'SCR')})
    ok = np.isfinite(M['A']) & np.isfinite(M['C'])
    for cl in (False, True):
        col = np.nonzero(M['est_etf'] == cl)[0]
        for t in np.nonzero(((M['S'][:, col] != 0) | (M['SR'][:, col] != 0)).any(axis=1))[0]:
            i = col[ok[t, col]]
            j = rng.permutation(i)
            for k in ('S', 'SC', 'SR', 'SCR'):
                N[k][t, j] = M[k][t, i]
    return N


def voisins(p):
    """Un seul réglage bouge à la fois, d'un petit pas, dans chaque sens."""
    actifs = ['ma_court', 'ma_long', 'perf_n', 'rs_min', 'ext_max_atr', 'stop_atr', 'be_atr', 'duree_max']
    actifs += ['objectif_atr'] if p['objectif_atr'] > 0 else []
    actifs += ['suiveur_atr'] if p['suiveur_atr'] > 0 else []
    if p['repli_achats'] != 'aucun' or p['repli_ventes'] != 'aucune':
        actifs += ['repli_rsi_achat', 'repli_stop_atr', 'repli_duree_max', 'repli_ma']
    if p['achats'] == 'aucun' and p['ventes'] == 'aucune':
        actifs = [a for a in actifs if a.startswith('repli')]
    return [dict(p, **{k: type(p[k])(p[k] + s * PAS[k])}) for k in actifs for s in (-1, 1)]


def etudier(tache):
    """Toutes les simulations d'une configuration (dans un processus séparé)."""
    cle, p, complet, graine = tache
    mois = pd.period_range(DEBUT, FIN, freq='M')
    rdt, som, nb, base = [], [], [], None
    for k, jeu in enumerate(JEUX):
        M = panneaux(*preparer(jeu, p), DEBUT, FIN)
        tr, cb, _ = simuler_panneaux([(0, M, p)])
        rdt.append(rendements_mensuels(cb).values)
        s, n = par_mois(tr, mois)
        som.append(s)
        nb.append(n)
        if k == 0:
            base, M0 = tr, M
    r = dict(cle=cle, rdt=np.mean(rdt, axis=0), som=np.mean(som, axis=0), nb=np.mean(nb, axis=0),
             R=base.sort_values('sortie_le')['R'].values)
    if not complet:
        return r
    rng = np.random.default_rng(graine)
    r['hasard'] = [float(simuler_panneaux([(0, melanger(M0, rng), p)])[0]['R'].mean()) for _ in range(TIRAGES_HASARD)]
    tr, cb, _ = simuler_panneaux([(0, M0, dict(p, glissement=2 * p['glissement']))])
    r['couts'] = mesures(tr, cb)
    r['voisins'], cache = [], {tuple(p[c] for c in CLES_SIGNAUX): M0}
    for q in voisins(p):
        c = tuple(q[x] for x in CLES_SIGNAUX)
        Mq = cache[c] if c in cache else panneaux(*preparer(JEUX[0], q), DEBUT, FIN)
        tr, cb, _ = simuler_panneaux([(0, Mq, q)])
        m = mesures(tr, cb)
        r['voisins'].append((esp(m), m['rendement_annuel']))
    return r


def tirer_blocs(n, rng):
    debuts = rng.integers(0, n, size=(REECHANTILLONS, math.ceil(n / BLOC)))
    return ((debuts[:, :, None] + np.arange(BLOC)) % n).reshape(REECHANTILLONS, -1)[:, :n]


def intervalle(x):
    return float(np.quantile(x, 0.05)), float(np.quantile(x, 0.95))


def analyser(etudes, spy, mois, graine=11):
    """Intervalles et probabilités, avec les mêmes mois tirés pour toutes les configurations (comparaisons appariées)."""
    rng = np.random.default_rng(graine)
    n = len(mois)
    I = tirer_blocs(n, rng)
    recent = np.nonzero(mois >= pd.Period(COUPURE, 'M'))[0]
    I2 = recent[tirer_blocs(len(recent), rng)]
    ref = etudes['ref']
    res, t_obs, t_max = {}, [], np.full(REECHANTILLONS, -np.inf)
    for cle, e in etudes.items():
        r = dict(esperance=e['som'].sum() / e['nb'].sum(), esperance_recente=e['som'][recent].sum() / max(1.0, e['nb'][recent].sum()))
        b = e['som'][I].sum(axis=1) / np.maximum(1.0, e['nb'][I].sum(axis=1))
        r['ic'], r['ic_recent'] = intervalle(b), intervalle(e['som'][I2].sum(axis=1) / np.maximum(1.0, e['nb'][I2].sum(axis=1)))
        if r['esperance'] > 0:  # positions nécessaires pour distinguer la règle de zéro (5 % de risque, 80 % de puissance)
            r['positions_necessaires'] = (1.645 + 0.842) ** 2 * float(b.var()) * e['nb'].sum() / r['esperance'] ** 2
        for nom, autre in (('charte', ref['rdt']), ('spy', spy)):
            d = e['rdt'] - autre
            bd = d[I].mean(axis=1)
            r[nom] = dict(avance=12 * d.mean(), ic=tuple(12 * x for x in intervalle(bd)), proba=float((bd > 0).mean()))
            if nom == 'charte' and cle != 'ref' and d.std() > 0:
                ec = bd.std()
                t_obs.append(d.mean() / ec)
                t_max = np.maximum(t_max, (bd - d.mean()) / ec)
        if len(e['R']) >= SERIE:
            s = np.convolve(e['R'], np.ones(SERIE) / SERIE, 'valid')
            r['serie'] = (float(np.quantile(s, 0.05)), float((s <= 0).mean()))
        if 'hasard' in e:
            h = np.array(e['hasard'])
            r['avance_hasard'], r['hasard_battu'] = r['esperance'] - float(h.mean()), float((h < r['esperance']).mean())
            r['couts'] = (esp(e['couts']), e['couts']['rendement_annuel'])
            r['voisins'] = e['voisins']
        res[cle] = r
    p_famille = float((t_max >= max(t_obs)).mean()) if t_obs else np.nan
    return res, p_famille


def criteres(r, ref):
    """Cinq critères fixés à l'avance (26/12/2026), comptés sans pondération."""
    v = r['voisins']
    au_dessus = sum(1 for _, a in v if a > ref['couts_simples'])
    return dict(esperance=r['ic'][0] > 0, hasard=r['hasard_battu'] >= 0.95, charte=r['charte']['proba'] >= 0.90,
                voisins=bool(v) and au_dessus >= 0.8 * len(v), couts=r['couts'][0] > 0 and r['couts'][1] > ref['couts'][1]), au_dessus


def main(f_reg, f_prop, f_sortie):
    global JEUX, FIN
    version, p_ref = lire_reglages(json.load(open(f_reg, encoding='utf-8')))
    props = lire_toutes(json.load(open(f_prop, encoding='utf-8')))
    univers = [REFERENCE] + [s for s in ACTIONS + ETF if s != REFERENCE]
    donnees, erreurs = charger_univers(univers, debut=DEBUT_DONNEES, journal=None, pause=0.0)
    if REFERENCE not in donnees or len(erreurs) > 10:
        raise RuntimeError(f'données incomplètes : {len(erreurs)} séries en erreur')
    FIN = donnees[REFERENCE].index[-1]
    JEUX = jeux_de_cours(donnees)
    taches, infos = [('ref', p_ref, True, 100)], {}
    for k, pr in enumerate(props):
        q, err = appliquer_modifs(p_ref, pr['modifications'])
        if err or q == p_ref:
            continue
        infos[pr['id']] = pr
        taches.append((pr['id'], q, norm(pr['statut']) != 'rejetee', 101 + k))
    with mp.get_context('fork').Pool(min(4, mp.cpu_count())) as pool:
        etudes = {e['cle']: e for e in pool.map(etudier, taches, chunksize=1)}
    mois = pd.period_range(DEBUT, FIN, freq='M')
    c = donnees[REFERENCE]['close']
    c = c[c.index >= pd.Timestamp(DEBUT) - pd.Timedelta(days=10)]
    base = c[c.index < pd.Timestamp(DEBUT)].iloc[-1]
    spy = rendements_mensuels(c[c.index >= pd.Timestamp(DEBUT)] / base * 100_000.0).values
    res, p_famille = analyser(etudes, spy, mois)
    ref = res['ref']
    ref['couts_simples'] = float(np.prod(1 + etudes['ref']['rdt']) ** (12 / len(mois)) - 1)
    maintenant = pd.Timestamp.now(tz='Europe/Paris').strftime('%Y-%m-%d %H:%M')

    def ic(x, f):
        return f'{f(x[0])} à {f(x[1])}'

    def r2(x):
        return sgn(round(x, 2) + 0.0) or '0,00'

    def pts(x):
        return ('+' if x > 0 else '') + fr(100 * x, 1)

    lignes, solides = [], 0
    for cle in ['ref'] + list(infos):
        r = res[cle]
        pr = infos.get(cle, dict(id=f'Charte v{version}', statut='En vigueur', description='Charte en vigueur (référence)'))
        detail = 'voisins' in r
        if cle == 'ref':
            crit, lecture = '', 'Référence'
        elif detail:
            tests, au_dessus = criteres(r, ref)
            k = sum(tests.values())
            crit = f'{k} sur 5'
            lecture = 'Solide' if k == 5 else 'À confirmer' if k >= 3 else 'Fragile'
            manque = [dict(esperance="espérance pas assez sûre", hasard='ne bat pas nettement le hasard', charte='avance sur la charte incertaine',
                           voisins='sensible aux réglages', couts='ne résiste pas à des coûts doublés')[x] for x, ok in tests.items() if not ok]
            lecture += (' : ' + ', '.join(manque)) if manque else ''
            solides += k == 5
        else:
            crit, lecture = '', 'Rejetée : comptée dans le test commun, sans détail'
        lignes.append(ligne(
            pr['id'], pr['description'], pr['statut'], r2(r['esperance']), ic(r['ic'], r2), r2(r['esperance_recente']), ic(r['ic_recent'], r2),
            r2(r['avance_hasard']) if detail else '', pct(r['hasard_battu'], 0) if detail else '',
            '' if cle == 'ref' else f"{pts(r['charte']['avance'])} ({ic(r['charte']['ic'], pts)})", '' if cle == 'ref' else pct(r['charte']['proba'], 0),
            f"{pts(r['spy']['avance'])} ; {pct(r['spy']['proba'], 0)}",
            '' if cle == 'ref' or not detail else f"{au_dessus} sur {len(r['voisins'])}", r2(r['couts'][0]) if detail else '',
            f"{r2(r['serie'][0])} ; {pct(r['serie'][1], 0)}" if 'serie' in r else '', crit, lecture))
    n_nec = ref.get('positions_necessaires')
    meilleure = max((x for x in infos if 'voisins' in res[x]), key=lambda x: res[x]['esperance'], default=None)
    n_meil = res[meilleure].get('positions_necessaires') if meilleure else None
    feuille = [
        ligne('Robustesse des propositions : ce qui reste une fois retirés la chance et les biais du test'),
        ligne('Calculé le', maintenant, "Cours jusqu'au", str(FIN.date()), 'Charte testée', f'version {version}'),
        ligne('Usage', "Information pour la revue du samedi : la règle d'adoption reste celle de l'onglet Laboratoire. Cinq critères fixés à l'avance : "
                       "espérance positive à 95 % ; au moins 95 % des tirages au hasard battus ; 90 % de chances de battre la charte ; 80 % des "
                       "réglages voisins au-dessus de la charte ; toujours positive et devant la charte avec des coûts doublés."),
        ligne('Test commun', f"{len(infos)} propositions essayées : si aucune ne valait mieux que la charte, la meilleure ferait aussi bien par chance "
                             f"dans {pct(p_famille, 0)} des cas. Sous 10 %, l'avance de la meilleure ne s'explique pas par le seul nombre d'essais."),
        ligne('Hasard', f"Mêmes jours, mêmes sens et mêmes sorties, mais titres tirés au sort ({TIRAGES_HASARD} tirages) : l'avance sur le hasard retire la "
                        "hausse générale du marché et le biais d'un univers choisi aujourd'hui parmi les sociétés qui ont réussi."),
        ligne('30 positions', "Dernière colonne chiffrée : moyenne sous laquelle une série de 30 positions ne tombe que dans 5 % des cas si la règle marche, "
                              "puis part des séries de 30 qui perdent quand même. "
                              + (f"Pour prouver que {meilleure} gagne, il faudrait environ {fr(round(n_meil, -2), 0)} positions." if n_meil else '')),
        ligne(),
        ligne('ID', 'Description', 'Statut', 'Espérance 2016-' + str(FIN.year) + ' (R)', 'Intervalle à 90 %', 'Espérance depuis 2022 (R)', 'Intervalle à 90 %',
              'Avance sur le hasard (R)', 'Tirages au hasard battus', 'Avance par an sur la charte (points, intervalle à 90 %)',
              'Probabilité de battre la charte', 'Avance par an sur SPY (points) ; probabilité de le battre', 'Réglages voisins au-dessus de la charte',
              'Espérance avec coûts doublés (R)', 'Série de 30 positions : seuil à 5 % (R) ; séries perdantes', 'Critères remplis', 'Lecture'),
    ] + lignes
    fin_col = chr(ord('A') + LARGEUR - 1)
    sortie = dict(effacer=[f"'Robustesse'!A1:{fin_col}60"],
                  ecritures=[dict(plage=f"'Robustesse'!A1:{fin_col}{len(feuille)}", valeurs=feuille)],
                  resume=(f"Robustesse : {len(infos)} propositions, {solides} solide(s) ; test commun {pct(p_famille, 0)} ; "
                          f"cours jusqu'au {FIN.date()}."),
                  details={k: {x: y for x, y in v.items()} for k, v in res.items()})
    json.dump(sortie, open(f_sortie, 'w', encoding='utf-8'), ensure_ascii=False, default=float)
    print(sortie['resume'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else 'robustesse.json')
