"""Test sur le passé de la charte de l'agent fictif (version mécanique, cours quotidiens).

Signal à la clôture, entrée à l'ouverture suivante, stop et objectif suivis avec les plus hauts et plus bas
du jour (stop supposé touché en premier si les deux le sont le même jour).
Famille tendance : passage du stop au prix d'entrée le lendemain du jour où le gain atteint be_atr ATR, stop suiveur
éventuel, sortie à la clôture de la séance duree_max.
Famille repli : pas d'objectif ; sortie à la clôture qui repasse la moyenne courte, ou au bout de repli_duree_max séances.
"""
import math

import numpy as np
import pandas as pd

from moteur import PARAMS_V1, REFERENCE, classe, indicateurs, regime, signaux, signaux_repli

OBJECTIF_BRUT = 0.10 / (1 - 0.314)  # 10 % net de PFU par mois = 14,58 % de plus-values réalisées


def preparer(donnees, p):
    ref = indicateurs(donnees[REFERENCE], p)
    reg = regime(ref)
    tables = {}
    for s, df in donnees.items():
        ind = indicateurs(df, p)
        sig, score, rs = signaux(ind, ref, reg, s, p)
        sig_r, score_r = signaux_repli(ind, ref, reg, s, p)
        ind['sig'], ind['score'], ind['rs'] = sig, score, rs
        ind['sig_r'], ind['score_r'] = sig_r, score_r
        tables[s] = ind
    return tables, reg, ref.index


COLONNES = dict(O='open', H='high', L='low', C='close', A='atr', S='sig', SC='score', SR='sig_r', SCR='score_r', MS='ma_s')


def panneaux(tables, reg, dates, debut, fin):
    """Matrices séances × valeurs lues par la simulation (cours, ATR, signaux et scores), avec le régime de chaque séance."""
    syms = sorted(tables)
    idx = dates[(dates >= pd.Timestamp(debut)) & (dates <= pd.Timestamp(fin))]
    M = {k: pd.concat({s: tables[s][c] for s in syms}, axis=1).reindex(idx).values.astype(float) for k, c in COLONNES.items()}
    M.update(RG=reg.reindex(idx).values, syms=syms, idx=idx, est_etf=np.array([classe(s) == 'etf' for s in syms]))
    return M


def simuler(tables, reg, dates, p, debut, fin, capital=100_000.0):
    return simuler_panneaux([(0, panneaux(tables, reg, dates, debut, fin), p)], capital)


def simuler_panneaux(versions, capital=100_000.0, hasard=None, etat=None):
    """Simulation séance par séance.

    versions : [(rang de la première séance, matrices, paramètres)], dans l'ordre ; une position garde les règles de la version
               qui l'a ouverte, les plafonds sont ceux de la version en vigueur le jour de l'entrée.
    hasard   : générateur numpy ; les signaux du jour sont alors pris au hasard au lieu d'être classés par score.
    etat     : dictionnaire qui reçoit les positions encore ouvertes et les liquidités à la dernière séance.
    """
    M = versions[0][1]
    syms, idx, est_etf = M['syms'], M['idx'], M['est_etf']
    O, H, L, C = (M[k] for k in ('O', 'H', 'L', 'C'))
    rang = np.zeros(len(idx) + 1, dtype=int)
    for v, (t0, _, _) in enumerate(versions):
        rang[t0:] = v
    cash, equite = capital, capital
    positions, attente, trades, courbe, brut_jour = {}, [], [], [], []
    for t in range(len(idx)):
        p = versions[rang[t]][2]
        g = p['glissement']
        # 1. entrées à l'ouverture (signaux de la veille)
        for (j, sens, atr_s, rg, fam) in attente:
            o = O[t, j]
            if j in positions or len(positions) >= p['lignes_max'] or not np.isfinite(o) or not np.isfinite(atr_s) or atr_s <= 0:
                continue
            fill = o * (1 + g) if sens > 0 else o * (1 - g)
            dist = (p['repli_stop_atr'] if fam == 'repli' else p['stop_atr']) * atr_s
            qte = math.floor(p['risque_position'] * equite / dist)
            plafond = (p['plafond_etf'] if est_etf[j] else p['plafond_action']) * equite
            qte = min(qte, math.floor(plafond / fill))
            risque_ouvert = sum(max(0.0, (pos['ref'] - pos['stop']) * pos['sens']) * pos['qte'] for pos in positions.values())
            qte = min(qte, math.floor(max(0.0, p['risque_total_max'] * equite - risque_ouvert) / dist))
            brut = sum(abs(pos['qte'] * pos['ref']) for pos in positions.values())
            qte = min(qte, math.floor(max(0.0, p['brut_max'] * equite - brut) / fill))
            if qte < 1:
                continue
            sans_objectif = fam == 'repli' or p['objectif_atr'] <= 0
            objectif = sens * math.inf if sans_objectif else fill + sens * p['objectif_atr'] * atr_s
            positions[j] = dict(sens=sens, qte=qte, entree=fill, stop=fill - sens * dist, objectif=objectif, r=dist, atr=atr_s, jour=t,
                                seances=0, be=False, suivi=False, extreme=fill, mae=0.0, mfe=0.0, cout=0.0, ref=fill, regime=rg, famille=fam, v=rang[t])
            cash -= sens * qte * fill
        attente = []
        # 2. suivi des positions pendant la séance
        for j, pos in list(positions.items()):
            o, h, l, c = O[t, j], H[t, j], L[t, j], C[t, j]
            if not np.isfinite(c):
                continue
            s_, sortie, raison = pos['sens'], None, None
            _, Mp, q = versions[pos['v']]
            ms, atr_j = Mp['MS'][t, j], Mp['A'][t, j]
            if pos['jour'] < t and np.isfinite(o):
                if (s_ > 0 and o <= pos['stop']) or (s_ < 0 and o >= pos['stop']):
                    sortie, raison = o, "stop (écart d'ouverture)"
                elif (s_ > 0 and o >= pos['objectif']) or (s_ < 0 and o <= pos['objectif']):
                    sortie, raison = o, "objectif (écart d'ouverture)"
            if sortie is None:
                if (s_ > 0 and l <= pos['stop']) or (s_ < 0 and h >= pos['stop']):
                    sortie, raison = pos['stop'], ('stop suiveur' if pos['suivi'] else "stop au prix d'entrée" if pos['be'] else 'stop')
                elif (s_ > 0 and h >= pos['objectif']) or (s_ < 0 and l <= pos['objectif']):
                    sortie, raison = pos['objectif'], 'objectif'
            pos['mae'] = min(pos['mae'], (l - pos['entree']) * s_ if s_ > 0 else (pos['entree'] - h))
            pos['mfe'] = max(pos['mfe'], (h - pos['entree']) if s_ > 0 else (pos['entree'] - l))
            if sortie is None:
                pos['seances'] += 1
                repli = pos['famille'] == 'repli'
                if repli and np.isfinite(ms) and ((s_ > 0 and c > ms) or (s_ < 0 and c < ms)):
                    sortie, raison = c, 'retour à la moyenne'
                elif pos['seances'] >= (q['repli_duree_max'] if repli else q['duree_max']):
                    sortie, raison = c, 'durée'
            if sortie is not None:
                fill = sortie * (1 - g) if s_ > 0 else sortie * (1 + g)
                cash += s_ * pos['qte'] * fill
                pnl = s_ * pos['qte'] * (fill - pos['entree']) - pos['cout']
                trades.append(dict(
                    symbole=syms[j], classe='ETF' if est_etf[j] else 'action', sens='achat' if s_ > 0 else 'vente à découvert',
                    regime=pos['regime'], entree_le=idx[pos['jour']].date(), sortie_le=idx[t].date(), seances=pos['seances'] + (0 if raison in ('durée', 'retour à la moyenne') else 1), famille=pos['famille'],
                    qte=pos['qte'], entree=pos['entree'], sortie=fill, raison=raison, pnl=pnl, R=pnl / (pos['qte'] * pos['r']),
                    mae_R=pos['mae'] / pos['r'], mfe_R=pos['mfe'] / pos['r']))
                del positions[j]
                continue
            pos['ref'] = c
            if pos['famille'] != 'tendance':
                continue
            if not pos['be'] and ((s_ > 0 and h >= pos['entree'] + q['be_atr'] * pos['atr']) or (s_ < 0 and l <= pos['entree'] - q['be_atr'] * pos['atr'])):
                pos['stop'] = max(pos['stop'], pos['entree']) if s_ > 0 else min(pos['stop'], pos['entree'])
                pos['be'] = True
            if q['suiveur_atr'] > 0 and np.isfinite(atr_j):
                pos['extreme'] = max(pos['extreme'], h) if s_ > 0 else min(pos['extreme'], l)
                suiveur = pos['extreme'] - s_ * q['suiveur_atr'] * atr_j
                if (s_ > 0 and suiveur > pos['stop']) or (s_ < 0 and suiveur < pos['stop']):
                    pos['stop'], pos['suivi'] = suiveur, True
        # 3. coûts de la nuit et valeur du compte
        longues = sum(pos['qte'] * pos['ref'] for pos in positions.values() if pos['sens'] > 0)
        courtes = sum(pos['qte'] * pos['ref'] for pos in positions.values() if pos['sens'] < 0)
        for pos in positions.values():
            if pos['sens'] < 0:
                frais = pos['qte'] * pos['ref'] * p['emprunt_annuel'] / 252
                pos['cout'] += frais
                cash -= frais
        if cash < 0:
            cash -= -cash * p['interet_marge'] / 252
        equite = cash + longues - courtes
        courbe.append(equite)
        brut_jour.append((longues + courtes) / equite if equite > 0 else np.nan)
        # 4. signaux de la clôture pour le lendemain, avec la version en vigueur ce jour-là
        _, Mv, p = versions[rang[t + 1]]
        if (t < len(idx) - 1 or etat is not None) and len(positions) < p['lignes_max']:
            S, SC, SR, SCR = Mv['S'][t], Mv['SC'][t], Mv['SR'][t], Mv['SCR'][t]
            cand = [(SC[j], j, int(S[j]), 'tendance') for j in np.nonzero(S != 0)[0] if j not in positions and np.isfinite(SC[j])]
            deja = {j for _, j, _, _ in cand}
            cand += [(SCR[j], j, int(SR[j]), 'repli') for j in np.nonzero(SR != 0)[0]
                     if j not in positions and j not in deja and np.isfinite(SCR[j])]
            cand.sort(reverse=True)
            if hasard is not None:
                hasard.shuffle(cand)
            attente = [(j, sens, Mv['A'][t, j], Mv['RG'][t], fam) for _, j, sens, fam in cand[: p['lignes_max'] - len(positions)]]
    if etat is not None:
        etat.update(liquidites=cash, valeur=equite, attente=[(syms[j], sens, fam) for j, sens, _, _, fam in attente],
                    positions=[dict(pos, symbole=syms[j], entree_le=idx[pos['jour']].date()) for j, pos in positions.items()])
    return pd.DataFrame(trades), pd.Series(courbe, index=idx), pd.Series(brut_jour, index=idx)


def mesures(trades, courbe, capital=100_000.0):
    m = {}
    n = len(trades)
    mois = max(1.0, (courbe.index[-1] - courbe.index[0]).days / 30.44)
    m['positions'] = n
    m['positions_par_mois'] = n / mois
    if n:
        R = trades['R']
        m['reussite'] = float((R > 0).mean())
        m['gain_moyen_R'] = float(R[R > 0].mean()) if (R > 0).any() else 0.0
        m['perte_moyenne_R'] = float(R[R <= 0].mean()) if (R <= 0).any() else 0.0
        m['esperance_R'] = float(R.mean())
        pertes = -R[R < 0].sum()
        m['facteur_profit'] = float(R[R > 0].sum() / pertes) if pertes > 0 else np.nan
    eq = pd.concat([pd.Series([capital], index=[courbe.index[0] - pd.Timedelta(days=1)]), courbe])
    r = eq.pct_change().dropna()
    annees = (eq.index[-1] - eq.index[0]).days / 365.25
    m['rendement_annuel'] = float((eq.iloc[-1] / eq.iloc[0]) ** (1 / annees) - 1) if annees > 0 else np.nan
    m['volatilite'] = float(r.std() * math.sqrt(252))
    m['sharpe'] = float(r.mean() / r.std() * math.sqrt(252)) if r.std() > 0 else np.nan
    m['perte_max'] = float((eq / eq.cummax() - 1).min())
    mens = eq.resample('ME').last().pct_change().dropna()
    m['mois_moyen'] = float(mens.mean())
    m['mois_median'] = float(mens.median())
    m['mois_positifs'] = float((mens > 0).mean())
    m['pire_mois'] = float(mens.min())
    m['meilleur_mois'] = float(mens.max())
    m['mois_objectif'] = float((mens >= OBJECTIF_BRUT).mean())
    return m


def monte_carlo(trades, courbe, risques=(0.005, 0.0075, 0.01, 0.015, 0.02, 0.03), chemins=20_000, graine=7):
    """Rejoue les positions observées, tirées au hasard, sur 12 mois, à différents risques par position."""
    rng = np.random.default_rng(graine)
    R = trades['R'].values
    parmois = trades.groupby(pd.to_datetime(trades['entree_le']).dt.to_period('M')).size()
    tous = pd.period_range(courbe.index[0], courbe.index[-1], freq='M')
    nb = parmois.reindex(tous, fill_value=0).values
    nmax = max(1, int(nb.max()))
    comptes = rng.choice(nb, size=(chemins, 12))                     # positions de chaque mois
    tirages = rng.choice(R, size=(chemins, 12, nmax))                # résultats tirés au hasard, en R
    masque = np.arange(nmax)[None, None, :] < comptes[:, :, None]
    lignes = []
    for r in risques:
        facteurs = np.where(masque, np.maximum(0.0, 1 + r * tirages), 1.0)
        par_mois = facteurs.prod(axis=2)                              # rendement de chaque mois
        chemin = np.cumprod(facteurs.reshape(chemins, -1), axis=1)    # valeur après chaque position
        pic = np.maximum.accumulate(np.concatenate([np.ones((chemins, 1)), chemin], axis=1), axis=1)[:, 1:]
        dd = (chemin / pic - 1).min(axis=1)
        annuel = par_mois.prod(axis=1) - 1
        mois_rdt = (par_mois - 1).ravel()
        lignes.append(dict(risque=r, mois_median=float(np.median(mois_rdt)), mois_objectif=float((mois_rdt >= OBJECTIF_BRUT).mean()),
                           annee_mediane=float(np.median(annuel)), p_annee_negative=float((annuel < 0).mean()),
                           p_perte_20=float((dd <= -0.20).mean()), p_perte_35=float((dd <= -0.35).mean()),
                           perte_max_mediane=float(np.median(dd))))
    return pd.DataFrame(lignes)
