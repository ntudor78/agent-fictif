"""Essais des programmes de l'agent sur des cours inventés, sans réseau : python3 test_programmes.py"""
import json
import os
import tempfile

import numpy as np
import pandas as pd

import moteur
import regles
import robustesse
import temoin
from moteur import ACTIONS, ETF, PARAMS_V1, REFERENCE, appliquer_modifs, indicateurs
from test_charte import panneaux, preparer, simuler, simuler_panneaux

REGLAGES = [['Paramètre', 'Valeur'], ['version', '1']]
echecs = []


def verifier(nom, ok, detail=''):
    print(('ok      ' if ok else 'ÉCHEC   ') + nom + (f' : {detail}' if detail and not ok else ''))
    if not ok:
        echecs.append(nom)


def cours_inventes(symboles, n=520, fin='2027-03-31', graine=3):
    jours = pd.bdate_range(end=fin, periods=n)
    rng = np.random.default_rng(graine)
    marche, out = rng.normal(0.0005, 0.009, n), {}
    for k, s in enumerate(symboles):
        r = marche * (1 if s == REFERENCE else rng.uniform(0.6, 1.4)) + (0 if s == REFERENCE else rng.normal(rng.normal(0, 0.0008), 0.014, n))
        c = 100 * np.exp(np.cumsum(r))
        o = c * np.exp(rng.normal(0, 0.004, n))
        h, l = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.005, n))), np.minimum(o, c) * (1 - abs(rng.normal(0, 0.005, n)))
        out[s] = pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=1e6), index=pd.DatetimeIndex(jours, name='date'))
    return out


def essai_moteur(donnees):
    p = PARAMS_V1
    tables, reg, cal = preparer(donnees, p)
    a = simuler(tables, reg, cal, p, cal[60], cal[-1])
    M = panneaux(tables, reg, cal, cal[60], cal[-1])
    b = simuler_panneaux([(0, M, p), (100, M, p)])
    verifier('deux versions identiques donnent le même résultat qu\'une seule', a[0].equals(b[0]) and np.array_equal(a[1].values, b[1].values))
    q = appliquer_modifs(p, 'ventes=aucune ; achats=aucun')[0]
    etat = {}
    c = simuler_panneaux([(0, M, p), (100, panneaux(*preparer(donnees, q), cal[60], cal[-1]), q)], etat=etat)
    entrees = pd.to_datetime(c[0]['entree_le'])
    verifier('aucune entrée après une version qui interdit tout', (entrees < M['idx'][100]).all() and all(x['jour'] < 100 for x in etat['positions']))
    avant = a[1].values[:100]
    verifier('la version suivante ne change pas le passé', np.array_equal(avant, c[1].values[:100]))
    N = robustesse.melanger(M, np.random.default_rng(1))
    memes = all((np.sort(N['S'][t]) == np.sort(M['S'][t])).all() for t in range(len(M['idx'])))
    etf = M['est_etf']
    verifier('le tirage au hasard garde le nombre, le sens et la classe des signaux', memes and (N['S'][:, etf].sum() == M['S'][:, etf].sum())
             and not np.array_equal(N['S'], M['S']))
    hausses = robustesse.plus_fortes_hausses(donnees)
    gains = {s: donnees[s]['close'].iloc[-1] / donnees[s]['close'].iloc[0] for s in ACTIONS if s != REFERENCE and s in donnees}
    attendu = sorted(gains, key=gains.get, reverse=True)[:robustesse.RETRAIT]
    verifier('robustesse : les plus fortes hausses sont des actions, dans l\'ordre', hausses == attendu and not set(hausses) & set(ETF), hausses)
    s = dict(esperance=0.10, esperance_ref=0.05, proba=0.85)
    verifier('robustesse : l\'avance tient sans les plus fortes hausses',
             robustesse.tient_sans(dict(sans=s)) and not robustesse.tient_sans(dict(sans=dict(s, proba=0.79)))
             and not robustesse.tient_sans(dict(sans=dict(s, esperance=0.04))) and not robustesse.tient_sans({}))


def essai_regles(donnees):
    p = PARAMS_V1
    ind = indicateurs(donnees['META'], p)
    x = ind.iloc[-1]
    entree_le = str(ind.index[-5].date())
    entree, atr0 = float(ind['close'].iloc[-5]), 4.0
    base = dict(symbole='META', quantite=10, prix_entree=entree, stop_initial=entree - 1.5 * atr0, entree_le=entree_le, stop=entree - 1.5 * atr0)
    plat = ind.copy()
    for c in ('high', 'low', 'close'):
        plat.iloc[-4:, plat.columns.get_loc(c)] = entree
    plat.iloc[-1, plat.columns.get_loc('atr')] = atr0
    r = regles.suivre(dict(base, cours=entree + 1.4 * atr0), plat, p, True)
    verifier('stop inchangé sous le seuil de 1,5 ATR', r['actions'] == ['Rien à faire'] and r['seances'] == 6, r)
    r = regles.suivre(dict(base, cours=entree + 1.5 * atr0), plat, p, True)
    verifier('stop au prix d\'entrée à 1,5 ATR de gain', r['stop_du'] == round(entree, 2) and 'Porter le stop' in r['actions'][0], r)
    r = regles.suivre(dict(base, cours=entree, extreme=entree + 1.6 * atr0), plat, p, True)
    verifier('le plus haut du jour suffit à remonter le stop', 'Porter le stop' in r['actions'][0], r)
    q = appliquer_modifs(p, 'suiveur_atr=3 ; objectif_atr=0')[0]
    r = regles.suivre(dict(base, stop=entree, cours=entree + 5 * atr0), plat, q, True)
    verifier('stop suiveur à 3 ATR du meilleur cours', r['stop_du'] == round(entree + 2 * atr0, 2), r)
    r = regles.suivre(dict(base, stop=entree + 2.5 * atr0, cours=entree + 5 * atr0), plat, q, True)
    verifier('un stop ne recule jamais', r['stop_du'] == round(entree + 2.5 * atr0, 2) and r['actions'] == ['Rien à faire'], r)
    court = dict(symbole='META', quantite=-10, prix_entree=entree, stop_initial=entree + 1.5 * atr0, entree_le=entree_le, stop=entree + 1.5 * atr0)
    r = regles.suivre(dict(court, cours=entree - 1.6 * atr0), plat, p, True)
    verifier('vente à découvert : stop ramené à l\'entrée', r['stop_du'] == round(entree, 2) and r['gain_R'] > 0, r)
    r = regles.suivre({k: v for k, v in dict(base, cours=entree).items() if k != 'stop'}, plat, p, True)
    verifier('stop manquant signalé', 'STOP MANQUANT' in r['actions'][0], r)
    r = regles.suivre(dict(base, entree_le=str(ind.index[-14].date()), cours=entree), plat, p, True)
    verifier('sortie à la 15e séance', any('15e séance' in a for a in r['actions']), r)

    regles.serie = lambda s, jusqua=None: donnees[s]
    ref = indicateurs(donnees[REFERENCE], p)
    spy = float(max(ref['ma_c'].iloc[-1], ref['ma_l'].iloc[-1]) * 1.02)
    cours = float(max(x['ma_c'], x['ma_l'], ind['close'].iloc[-20] * 1.25))
    cours = min(cours, float(x['ma_c'] + 2.4 * x['atr']))
    entrees = dict(reglages='version=7 ; achats=tous ; rs_min=0 ; ext_max_atr=9 ; ventes=aucune', compte=dict(valeur=100000, veille=100000), spy=spy, positions=[],
                   seance_ouverte=True)

    def ordre(**k):
        e = dict(entrees, ordre=dict(dict(symbole='META', sens='achat', cours=cours, conviction='moyenne', seances_avant_resultats=20), **k.pop('ordre', {})), **k)
        with tempfile.TemporaryDirectory() as d:
            json.dump(e, open(os.path.join(d, 'e.json'), 'w'))
            regles.main(os.path.join(d, 'e.json'), os.path.join(d, 's.json'))
            return json.load(open(os.path.join(d, 's.json')))

    s = ordre()
    o = s['ordre']
    dist = 1.5 * float(x['atr'])
    verifier('réglages lus en texte', s['version'] == '7')
    verifier('risque de 0,75 % respecté', o['risque'] <= 0.0075 + 1e-9 and (o['risque'] > 0.0070 or o['quantite_limitee_par'] != 'risque par position'), o)
    verifier('stop et objectif', abs(o['stop'] - (cours - dist)) < 0.01 and abs(o['objectif'] - (cours + 2 * dist)) < 0.01, o)
    verifier('résultats trop proches : refus', ordre(ordre=dict(seances_avant_resultats=3))['ordre']['verdict'] == 'REFUS')
    verifier('conviction faible : refus', ordre(ordre=dict(conviction='faible'))['ordre']['verdict'] == 'REFUS')
    verifier('vente interdite par les réglages : refus', ordre(ordre=dict(sens='vente'))['ordre']['verdict'] == 'REFUS')
    verifier('perte du jour de 3 % : refus', ordre(compte=dict(valeur=96900, veille=100000))['ordre']['verdict'] == 'REFUS')
    o2 = ordre(compte=dict(valeur=100000, veille=100000, plus_haut=112000))['ordre']
    verifier('risque divisé par deux à 10 % sous le plus haut', o2['risque'] <= 0.00375 + 1e-9, o2)
    autres = [s for s in ACTIONS if s != 'META'][:6]
    pos = [dict(symbole=a, quantite=200, prix_entree=float(donnees[a]['close'].iloc[-1]), stop_initial=float(donnees[a]['close'].iloc[-1]) - 5,
                entree_le=entree_le) for a in autres]
    c6 = {a: float(donnees[a]['close'].iloc[-1]) for a in autres}
    s = ordre(positions=pos, cours=c6, stops={a: c6[a] - 5 for a in autres})
    verifier('risque total plafonné à 6 %', abs(s['totaux']['risque_ouvert'] - 0.06) < 1e-6 and s['ordre']['verdict'] == 'REFUS'
             and s['ordre']['quantite_limitee_par'] == 'risque total', s['ordre'])

    # changement de charte : une position garde les règles de sortie de la version qui l'a ouverte
    v1 = temoin.compact(p)  # le texte que le témoin garde pour chaque version ('Témoin'!D21:D32)
    haut = float(donnees['META']['high'].iloc[-4:].max())
    ouverte = dict(symbole='META', quantite=10, prix_entree=round(haut * 0.8, 2), stop_initial=round(haut * 0.78, 2), entree_le=entree_le, famille='tendance', version='1')
    v2 = dict(reglages='version=2 ; achats=actions ; ventes=aucune ; suiveur_atr=3 ; objectif_atr=0', cours=dict(META=haut), stops=dict(META=round(haut * 0.8, 2)))
    s = ordre(positions=[dict(ouverte, reglages=v1)], ordre=dict(symbole='MSFT', cours=float(donnees['MSFT']['close'].iloc[-1])), **v2)
    verifier('position de la charte v1 : pas de stop suiveur sous la v2', s['suivi'][0]['actions'] == ['Rien à faire'] and s['suivi'][0]['charte'] == '1'
             and 'règles de la charte v1' in s['texte'] and not s['donnees_a_verifier'], s['suivi'][0])
    s = ordre(positions=[dict(ouverte, reglages=v1)], regles_communes=True, ordre=dict(symbole='MSFT', cours=float(donnees['MSFT']['close'].iloc[-1])), **v2)
    verifier('règles communes : la v2 s\'applique à toutes les positions', 'stop suiveur' in s['suivi'][0]['actions'][0] and s['suivi'][0]['charte'] == '2', s['suivi'][0])
    s = ordre(positions=[ouverte], ordre=dict(symbole='MSFT', cours=float(donnees['MSFT']['close'].iloc[-1])), **v2)
    verifier('réglages d\'une ancienne version introuvables : signalé', any('introuvables' in x for x in s['donnees_a_verifier']), s['donnees_a_verifier'])
    s = ordre(positions=[dict(ouverte, version='2')], ordre=dict(symbole='MSFT', cours=float(donnees['MSFT']['close'].iloc[-1])), **v2)
    verifier('position ouverte sous la v2 : stop suiveur', 'stop suiveur' in s['suivi'][0]['actions'][0], s['suivi'][0])
    q = regles.reglages(v1)[1]
    verifier('réglages gardés par le témoin relus à l\'identique', all(q[k] == p[k] for k in q if k in p), {k: (q[k], p.get(k)) for k in q if q[k] != p.get(k)})


def essai_temoin(donnees):
    c = {s: float(donnees[s]['close'].iloc[-1]) for s in ('META', 'MSFT')}
    v = temoin.valeur_agent(dict(valeur=1, liquidites=50000, compte=[dict(symbole='META', quantite=10, valeur=0), dict(symbole='MSFT', quantite=-5, valeur=0),
                                                                    dict(symbole='BTCUSD', quantite=0.1, valeur=4900)]), donnees)
    verifier('valeur de l\'agent à la clôture du témoin', abs(v - (50000 + 10 * c['META'] - 5 * c['MSFT'] + 4900)) < 1e-6, v)
    verifier('valeur de l\'agent : repli sur la dernière valeur notée', temoin.valeur_agent(dict(valeur='100 060,85'), donnees) == 100060.85)
    temoin.charger_cours = lambda debut: (dict(donnees), {})
    agent = dict(valeur=100500, closes_n=1, closes_somme_R=-1.0,
                 positions=[dict(symbole='META', quantite=5, prix_entree=float(donnees['META']['close'].iloc[-1]) - 2, stop_initial=float(donnees['META']['close'].iloc[-1]) - 4)])
    cellules = {}

    def passage(jour, reglages):
        with tempfile.TemporaryDirectory() as d:
            f = lambda n: os.path.join(d, n)
            etat = [[cellules.get((i, c), '') for c in 'ABCD'] for i in range(20, 35)] if cellules else []
            json.dump(reglages, open(f('r.json'), 'w'))
            json.dump(etat, open(f('t.json'), 'w'))
            json.dump(agent, open(f('a.json'), 'w'))
            temoin.TIRAGES = 20
            temoin.main(f('r.json'), f('t.json'), f('a.json'), f('s.json'), jour)
            s = json.load(open(f('s.json')))
        for e in s['ecritures']:
            debut = int(e['plage'].split('!A')[1].split(':')[0])
            for i, l in enumerate(e['valeurs']):
                for c, v in zip('ABCDEFGH', l):
                    cellules[(debut + i, c)] = v
        n = [k for k in cellules if k[0] > 60 and k[1] == 'A']
        cellules[(34, 'A')], cellules[(34, 'D')] = 'Dernière séance écrite', len(n)
        dernier = max(n)[0]
        cellules[(34, 'B')], cellules[(34, 'C')] = cellules[(dernier, 'A')], cellules[(dernier, 'B')]
        return s

    passage('2027-01-15', REGLAGES)
    n1 = cellules[(34, 'D')]
    s = passage('2027-01-15', REGLAGES)
    verifier('témoin : même jour relancé, rien n\'est ajouté', cellules[(34, 'D')] == n1 and '0 séance' in s['resume'], s['resume'])
    passage('2027-01-20', REGLAGES)
    verifier('témoin : trois séances de plus', cellules[(34, 'D')] == n1 + 3, cellules[(34, 'D')])
    v2 = REGLAGES[:1] + [['version', '2'], ['ventes', 'aucune'], ['regime_achats', 'haussier']]
    s = passage('2027-01-22', v2)
    verifier('témoin : nouvelle charte inscrite avec sa date d\'effet', cellules.get((22, 'A')) == '2' and cellules[(22, 'B')] == '2027-01-23', cellules.get((22, 'B')))
    s = passage('2027-02-10', v2)
    ver = [cellules[(i, 'H')] for i in range(61, 61 + cellules[(34, 'D')])]
    verifier('témoin : la courbe suit la version en vigueur', ver == sorted(ver) and set(ver) == {'1', '2'} and 'attention' not in s['resume'], s['resume'])
    c, x = donnees['META']['close'], agent['positions'][0]
    attendu = (-1.0 + (float(c[c.index <= '2027-02-10'].iloc[-1]) - x['prix_entree']) / 2) / 2  # une position close à -1 R, une ouverte
    verifier('témoin : résultat de l\'agent en R', abs(cellules[(5, 'F')] - attendu) < 0.001 and cellules[(5, 'D')] == 2, (cellules[(5, 'F')], attendu))


if __name__ == '__main__':
    donnees = cours_inventes([REFERENCE] + [s for s in ACTIONS + ETF if s != REFERENCE])
    essai_moteur(donnees)
    essai_regles(donnees)
    essai_temoin(donnees)
    print(f'{len(echecs)} échec(s)' if echecs else 'Tous les essais sont réussis.')
    raise SystemExit(1 if echecs else 0)
