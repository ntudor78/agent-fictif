"""Portefeuille témoin : la charte appliquée par un programme, sans aucun jugement, depuis le lancement de l'agent.

Usage : python3 temoin.py reglages.json etat.json agent.json sortie.json [AAAA-MM-JJ : dernière séance à prendre, pour un essai]
  reglages.json : lignes de l'onglet Réglages (charte en vigueur)
  etat.json     : lignes de 'Témoin'!A20:D34, telles que lues dans le Sheet (versions de la charte ; dernière séance écrite) ; [] la première fois
  agent.json    : texte de la cellule 'À traiter'!B26 (valeur du compte, positions closes et ouvertes de l'agent), auquel la tâche ajoute, d'après
                  Alpaca, "liquidites" (cash) et "compte" : [{"symbole", "quantite" (négative à découvert), "valeur" (market_value)}] ; la valeur du
                  compte est alors calculée à la même clôture que le témoin. {} si rien n'est disponible
Écrit sortie.json : {"effacer": [plages], "ecritures": [{"plage", "valeurs"}], "resume": texte}, comme labo.py.

Trois comptes de 100 000 $ suivent les mêmes règles depuis le 16/12/2026 :
  - l'agent, qui choisit parmi les signaux, attend, renonce ;
  - le témoin, qui prend chaque matin, à l'ouverture, les signaux de la veille les mieux classés, tant qu'il reste une place ;
  - le hasard : 400 comptes qui prennent les mêmes signaux, mais tirés au sort.
L'agent face au témoin mesure ce que son jugement ajoute ; le témoin face au hasard, ce que vaut le classement de la charte.
Une nouvelle version de la charte s'applique aux entrées à partir de la première séance qui suit son inscription dans Réglages.
"""
import json
import sys

import numpy as np
import pandas as pd

from labo import fr, pct, sgn, texte
from moteur import ACTIONS, ETF, REFERENCE, charger, charger_univers, lire_reglages, nombre_fr
from test_charte import panneaux, preparer, simuler_panneaux

LANCEMENT = '2026-12-16'          # première séance entière après le lancement (15/12/2026, 20 h 43) : entrées sur les signaux du 15/12
CAPITAL, TIRAGES = 100_000.0, 400
L_ETAT, N_VERSIONS = 20, 12       # ligne 20 : titres ; lignes 21 à 32 : versions de la charte ; ligne 34 : dernière séance écrite
L_COURBE, LARGEUR = 60, 8         # ligne 60 : titres de la courbe ; une ligne par séance ensuite


def ligne(*v):
    """Les nombres restent des nombres ; les textes sont protégés comme dans labo.py."""
    v = [x if isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x) else '' if isinstance(x, float) else texte(x) for x in v]
    return (v + [''] * LARGEUR)[:LARGEUR]


def compact(p):
    """Tous les réglages sur une ligne, dans un ordre stable, pour les relire tels quels."""
    return ' ; '.join(f'{k}={p[k]}' for k in sorted(p) if k not in ('glissement', 'emprunt_annuel', 'interet_marge'))


def depuis_compact(t, modele):
    p = dict(modele)
    for m in t.split(' ; '):
        k, v = m.split('=', 1)
        p[k] = type(modele[k])(float(v)) if isinstance(modele[k], (int, float)) else v
    return p


def lire_etat(lignes, modele):
    """Versions déjà vues, dernière séance écrite, sa valeur et le nombre de séances écrites."""
    lignes = [list(l) + [''] * 4 for l in (lignes or [])]
    versions = [dict(version=str(l[0]).strip(), effet=str(l[1]).strip()[:10], p=depuis_compact(str(l[3]).strip(), modele))
                for l in lignes[1:1 + N_VERSIONS] if str(l[0]).strip() and str(l[3]).strip()]
    fin = lignes[34 - L_ETAT] if len(lignes) > 34 - L_ETAT else ['', '', '', '']
    nb = int(nombre_fr(fin[3]) or 0)
    return versions, (str(fin[1]).strip()[:10] if nb else ''), nombre_fr(fin[2]), nb


def charger_cours(debut):
    """Cours du scanner s'ils remontent assez loin, sinon une série plus longue dans un dossier à part."""
    univers = [REFERENCE] + [s for s in ACTIONS + ETF if s != REFERENCE]
    try:
        if charger(REFERENCE, 'donnees').index[0] <= pd.Timestamp(debut) + pd.Timedelta(days=80):
            return charger_univers(univers, journal=None, pause=0.0)
    except Exception:  # noqa: BLE001
        pass
    return charger_univers(univers, 'donnees_temoin', debut=debut, journal=None)


def R_ouvert(pos):
    return (pos['ref'] - pos['entree']) * pos['sens'] / pos['r']


def bilan_agent(agent, donnees):
    """Résultat moyen par position de l'agent, en R, positions ouvertes comprises à la dernière clôture."""
    n, somme, absents = int(agent.get('closes_n') or 0), float(agent.get('closes_somme_R') or 0), []
    ouvertes = agent.get('positions') or []
    for x in ouvertes:
        r = abs(float(x['prix_entree']) - float(x['stop_initial']))
        if x['symbole'] not in donnees or r <= 0:
            absents.append(x['symbole'])
            continue
        c = float(donnees[x['symbole']]['close'].iloc[-1])
        somme += (c - float(x['prix_entree'])) * (1 if float(x['quantite']) > 0 else -1) / r
        n += 1
    return n, len(ouvertes), (somme / n if n else np.nan), absents


def valeur_agent(agent, donnees):
    """Valeur du compte à la dernière clôture : liquidités + quantités × clôtures officielles ; à défaut, la dernière valeur notée."""
    if agent.get('liquidites') in (None, ''):
        return nombre_fr(agent.get('valeur'))
    v = float(agent['liquidites'])
    for x in agent.get('compte') or []:
        s = x['symbole']
        v += float(x['quantite']) * float(donnees[s]['close'].iloc[-1]) if s in donnees else float(x['valeur'])
    return v


def main(f_reg, f_etat, f_agent, f_sortie, jusqua=None):
    version, p = lire_reglages(json.load(open(f_reg, encoding='utf-8')))
    agent = json.load(open(f_agent, encoding='utf-8')) or {}
    donnees, erreurs = charger_cours((pd.Timestamp(LANCEMENT) - pd.Timedelta(days=420)).strftime('%Y-%m-%d'))
    if REFERENCE not in donnees or len(erreurs) > 10:
        raise RuntimeError(f'données incomplètes : {len(erreurs)} séries en erreur')
    if jusqua:
        donnees = {s: d[d.index <= pd.Timestamp(jusqua)] for s, d in donnees.items()}
    cal = donnees[REFERENCE].index
    fin = cal[-1]
    if fin < pd.Timestamp(LANCEMENT):
        raise RuntimeError('aucune séance depuis le lancement')
    aujourdhui = pd.Timestamp(jusqua) + pd.Timedelta(days=1) if jusqua else pd.Timestamp.now(tz='America/New_York').normalize().tz_localize(None)
    versions, derniere, valeur_ecrite, nb = lire_etat(json.load(open(f_etat, encoding='utf-8')), p)
    nouvelle = not versions or compact(versions[-1]['p']) != compact(p)
    if nouvelle:
        effet = LANCEMENT if not versions else max(aujourdhui, fin + pd.Timedelta(days=1)).strftime('%Y-%m-%d')
        versions.append(dict(version=version, effet=effet, p=dict(p)))
    veille = cal[cal < pd.Timestamp(LANCEMENT)][-1]  # les signaux du 15/12 donnent les entrées du 16/12
    idx = cal[(cal >= veille) & (cal <= fin)]
    suite = []
    for v in versions:
        t0 = int(np.searchsorted(idx.values, np.datetime64(pd.Timestamp(v['effet']))))
        suite.append((0 if not suite else t0, panneaux(*preparer(donnees, v['p']), veille, fin), v['p']))
    etat = {}
    tr, cb, br = simuler_panneaux(suite, CAPITAL, etat=etat)
    rng = np.random.default_rng(20261215)
    T, r_hasard = [], []
    for _ in range(TIRAGES):
        e = {}
        th, ch, _ = simuler_panneaux(suite, CAPITAL, hasard=rng, etat=e)
        T.append(ch.values)
        rs = (list(th['R']) if len(th) else []) + [R_ouvert(x) for x in e['positions']]
        r_hasard.append(np.mean(rs) if rs else np.nan)
    T, r_hasard = np.array(T), np.array(r_hasard)[np.isfinite(r_hasard)]
    spy = donnees[REFERENCE]['close'].reindex(idx)
    spy = CAPITAL * spy / spy.iloc[0]  # dividendes compris (clôtures ajustées)
    closes, ouvertes = (list(tr['R']) if len(tr) else []), [R_ouvert(x) for x in etat['positions']]
    moyen = float(np.mean(closes + ouvertes)) if closes + ouvertes else np.nan
    n_ag, n_ouv, r_ag, absents = bilan_agent(agent, donnees)
    maintenant = pd.Timestamp.now(tz='Europe/Paris').strftime('%Y-%m-%d %H:%M')

    def rang(x):
        return round(float((r_hasard < x).mean()), 4) if len(r_hasard) and np.isfinite(x) else ''

    def d2(x):
        return round(float(x), 2)

    def q(x, a):
        return float(np.quantile(x, a)) if len(x) else np.nan

    v_ag = valeur_agent(agent, donnees)
    tete = [
        ligne("Portefeuille témoin : la charte appliquée par un programme, sans jugement, face à l'agent"),
        ligne('Calculé le', maintenant, 'Séance', str(fin.date()), 'Charte', f"version {versions[-1]['version']}"),
        ligne('Lecture', "L'agent face au témoin : ce que son jugement ajoute ou retire. Le témoin face au hasard : ce que vaut le classement de la charte. "
                         "Avant une centaine de positions, un écart relève surtout de la chance."),
        ligne('Compte', 'Valeur (USD)', 'Performance', 'Positions prises', 'dont ouvertes', 'Résultat moyen par position (R)', 'Tirages au hasard battus (R)', 'Exposition brute'),
        ligne('Agent', d2(v_ag) if v_ag else '', round(v_ag / CAPITAL - 1, 6) if v_ag else '', n_ag, n_ouv, round(r_ag, 3) if n_ag else '', rang(r_ag)),
        ligne('Témoin (programme)', d2(cb.iloc[-1]), round(cb.iloc[-1] / CAPITAL - 1, 6), len(closes + ouvertes), len(ouvertes),
              round(moyen, 3) if closes + ouvertes else '', rang(moyen), round(float(br.iloc[-1]), 4)),
        ligne('Hasard : médiane', d2(np.median(T[:, -1])), round(float(np.median(T[:, -1])) / CAPITAL - 1, 6), '', '', round(q(r_hasard, 0.5), 3)),
        ligne('Hasard : 5 % des tirages sous', d2(q(T[:, -1], 0.05)), round(q(T[:, -1], 0.05) / CAPITAL - 1, 6), '', '', round(q(r_hasard, 0.05), 3)),
        ligne('Hasard : 5 % des tirages au-dessus', d2(q(T[:, -1], 0.95)), round(q(T[:, -1], 0.95) / CAPITAL - 1, 6), '', '', round(q(r_hasard, 0.95), 3)),
        ligne('SPY, dividendes compris', d2(spy.iloc[-1]), round(float(spy.iloc[-1]) / CAPITAL - 1, 6)),
    ]
    place = versions[-1]['p']['lignes_max'] - len(ouvertes)
    prochaines = ', '.join(f"{'achat' if s > 0 else 'vente'} {n}" for n, s, _ in etat['attente'][:max(0, place)])
    bloc = [ligne('Positions ouvertes du témoin', 'Sens', 'Entrée le', "Prix d'entrée", 'Stop', 'Dernière clôture', 'Résultat (R)', f"Prochaine ouverture : {prochaines or 'aucune entrée'}")]
    for x in sorted(etat['positions'], key=lambda x: (str(x['entree_le']), x['symbole'])):
        bloc.append(ligne(x['symbole'], 'Achat' if x['sens'] > 0 else 'Vente à découvert', str(x['entree_le']), d2(x['entree']), d2(x['stop']), d2(x['ref']),
                          round(R_ouvert(x), 2), x['famille']))
    ecr = [dict(plage="'Témoin'!A1:H10", valeurs=tete), dict(plage=f"'Témoin'!A11:H{10 + len(bloc[:9])}", valeurs=bloc[:9])]
    if nouvelle:
        k, v = L_ETAT + len(versions), versions[-1]
        if len(versions) > N_VERSIONS:
            raise RuntimeError("plus de place pour les versions de la charte dans l'onglet Témoin (lignes 21 à 32)")
        ecr.append(dict(plage=f"'Témoin'!A{k}:D{k}", valeurs=[[v['version'], v['effet'], maintenant, compact(v['p'])]]))
    rang_v = np.zeros(len(idx), dtype=int)
    for i, (t0, _, _) in enumerate(suite):
        rang_v[t0:] = i
    ouv, jours = np.zeros(len(idx), dtype=int), {str(j.date()): t for t, j in enumerate(idx)}
    for _, x in (tr.iterrows() if len(tr) else []):
        ouv[jours[str(x['entree_le'])]:jours[str(x['sortie_le'])]] += 1
    for x in etat['positions']:
        ouv[x['jour']:] += 1
    lignes = [[str(j.date()), d2(cb.iloc[t]), d2(np.median(T[:, t])), d2(np.quantile(T[:, t], 0.05)), d2(np.quantile(T[:, t], 0.95)), int(ouv[t]), d2(spy.iloc[t]),
               versions[rang_v[t]]['version']] for t, j in enumerate(idx) if j >= pd.Timestamp(LANCEMENT) and str(j.date()) > derniere]
    if lignes:
        a = L_COURBE + 1 + nb
        ecr.append(dict(plage=f"'Témoin'!A{a}:H{a + len(lignes) - 1}", valeurs=lignes))
    alertes = []
    if derniere in jours and valeur_ecrite and abs(cb.iloc[jours[derniere]] / valeur_ecrite - 1) > 0.002:
        alertes.append(f'la séance du {derniere} se recalcule à {fr(cb.iloc[jours[derniere]], 0)} $ au lieu de {fr(valeur_ecrite, 0)} $')
    if absents:
        alertes.append("positions de l'agent hors de l'univers, non comptées en R : " + ', '.join(absents))
    resume = (f"Témoin au {fin.date()} : {pct(cb.iloc[-1] / CAPITAL - 1, 2, True)} ({sgn(moyen) or '0,00'} R par position) ; agent "
              + (f"{pct(v_ag / CAPITAL - 1, 2, True)} ({sgn(r_ag) or '0,00'} R, mieux que {pct(rang(r_ag), 0)} des tirages au hasard)" if v_ag and n_ag else 'non fourni')
              + f" ; {len(lignes)} séance(s) ajoutée(s)" + (f' ; charte v{version} prise en compte' if nouvelle else '')
              + (' ; attention : ' + ' ; '.join(alertes) if alertes else ''))
    json.dump(dict(effacer=["'Témoin'!A5:H19"], ecritures=ecr, resume=resume), open(f_sortie, 'w', encoding='utf-8'), ensure_ascii=False, default=float)
    print(resume)


if __name__ == '__main__':
    main(*sys.argv[1:6])
