"""Règles de la charte appliquées par programme : suivi des positions et contrôle avant ordre.

    python3 regles.py entree.json sortie.json [AAAA-MM-JJ : dernière séance close à prendre, pour un essai]

entree.json (nombres JSON avec un point décimal) :
  reglages   texte de la cellule 'À traiter'!B7 (« version=1 ; achats=tous ; … »), ou lignes de 'Réglages'!A1:B40
  compte     {"valeur": equity, "veille": last_equity, "plus_haut": plus haut des clôtures (facultatif)}
  spy        dernier cours de SPY
  positions  contenu de la cellule 'À traiter'!B25, tel quel : [{"symbole", "quantite" (négative à découvert), "prix_entree", "stop_initial",
               "entree_le" (AAAA-MM-JJ, New York), "famille", "version" et, pour une version antérieure à la charte en vigueur,
               "reglages" (texte des réglages de cette version)}] ; "theme" facultatif
  cours      {"META": dernier cours, …} pour chaque position
  stops      {"META": stop actif chez Alpaca, …} ; une position sans stop est signalée
  extremes   facultatif : {"META": plus haut du jour (plus bas pour une vente à découvert), …}
  ordre      facultatif : {"symbole", "sens" ("achat" ou "vente"), "cours", "prix_limite" (facultatif), "conviction" ("moyenne" ou "forte"),
               "famille" (facultatif), "theme" (facultatif), "seances_avant_resultats" (facultatif, nombre de séances)}
  regles_communes  facultatif : true pour appliquer la charte en vigueur à toutes les positions, si elle le prévoit (par défaut, chaque position
               garde les règles de sortie de la version qui l'a ouverte, comme au laboratoire et dans le portefeuille témoin)
  limites    facultatif : limites de la charte qui ne sont pas dans Réglages, si une nouvelle version les change (voir LIMITES)

sortie.json : {"suivi": [une ligne par position : action à faire, stop dû, gain en R et en ATR, séances], "totaux": {...},
               "ordre": {"verdict": "OK" ou "REFUS", "raisons", "controles", "quantite", "stop", "objectif", ...}, "texte": résumé}

Le programme applique la règle telle que le laboratoire l'a testée : le seuil de remontée du stop se mesure avec l'ATR de l'entrée
(distance au stop initial / stop_atr), pas avec l'ATR du jour. Il ne passe aucun ordre et ne juge ni la thèse ni l'actualité.
"""
import json
import math
import sys

import numpy as np
import pandas as pd

from moteur import PARAMS_V1, REFERENCE, _choix, appliquer_modifs, charger, classe, indicateurs, lire_reglages

# Limites de la charte v1 qui ne figurent pas dans l'onglet Réglages (colonnes « Taille des positions », « Levier… », « Gestion du risque »).
LIMITES = dict(
    risque_forte=0.015,        # perte au stop, conviction forte (la conviction moyenne suit risque_position)
    net_min=-0.75, net_max=1.0,
    theme_max=0.03,            # risque aux stops dans un même thème
    perte_jour_max=0.03,       # au-delà : plus de nouvelle position ce jour-là
    baisse_max=0.10,           # au-delà : risque par ligne divisé par deux
    seances_resultats=3,       # pas d'entrée à ce nombre de séances ou moins des résultats
)


def fr(x, d=2):
    return f'{x:,.{d}f}'.replace(',', chr(0x202F)).replace('.', ',')


def pc(x, d=2):
    return fr(100 * x, d) + ' %'


def reglages(x):
    """Réglages en vigueur : lignes de l'onglet, ou texte « version=1 ; achats=tous ; … »."""
    if isinstance(x, list):
        return lire_reglages(x)
    morceaux = [m.strip() for m in str(x).split(';') if m.strip()]
    version = next((m.split('=', 1)[1].strip() for m in morceaux if m.lower().startswith('version=')), '?')
    p, err = appliquer_modifs(PARAMS_V1, ' ; '.join(m for m in morceaux if not m.lower().startswith('version=')))
    if err:
        raise ValueError('Réglages invalides : ' + err)
    return version, p


def regles_de(pos, version, p):
    """Règles de sortie d'une position : celles de la version de la charte qui l'a ouverte ; renvoie (paramètres, version, remarque)."""
    v = str(pos.get('version') or version).strip()
    if v == str(version).strip():
        return p, v, ''
    if not pos.get('reglages'):
        return p, str(version), f"{pos['symbole']} : réglages de la charte v{v} introuvables, ceux de la v{version} sont appliqués"
    return reglages(pos['reglages'])[1], v, ''


def serie(symbole, jusqua=None):
    df = charger(symbole, debut=(pd.Timestamp.today() - pd.Timedelta(days=430)).strftime('%Y-%m-%d'))
    return df[df.index <= pd.Timestamp(jusqua)] if jusqua else df


def regime_au_cours(ref, cours):
    x = ref.iloc[-1]
    if cours < x['ma_c'] and cours < x['ma_l']:
        return 'baissier'
    return 'haussier' if cours > x['ma_c'] and cours > x['ma_l'] else 'neutre'


def suivre(pos, ind, p, seance_en_cours):
    """Ce que la charte demande pour une position au cours du moment."""
    q, sens = float(pos['quantite']), 1 if float(pos['quantite']) > 0 else -1
    entree, stop0, cours = float(pos['prix_entree']), float(pos['stop_initial']), float(pos['cours'])
    stop = float(pos['stop']) if pos.get('stop') not in (None, '') else None
    repli = pos.get('famille') == 'repli'
    r = abs(entree - stop0)
    atr0 = r / (p['repli_stop_atr'] if repli else p['stop_atr'])
    depuis = ind[ind.index >= pd.Timestamp(pos['entree_le'])]
    apres = depuis.iloc[1:]  # le plus haut du jour de l'entrée peut dater d'avant l'achat : seule la clôture de ce jour compte
    haut = max([cours, entree] + list(depuis['close'].iloc[:1]) + list(apres['high' if sens > 0 else 'close']))
    bas = min([cours, entree] + list(depuis['close'].iloc[:1]) + list(apres['low' if sens < 0 else 'close']))
    extreme = haut if sens > 0 else bas
    if pos.get('extreme') not in (None, ''):
        extreme = max(extreme, float(pos['extreme'])) if sens > 0 else min(extreme, float(pos['extreme']))
    seances = len(depuis) + (1 if seance_en_cours else 0)
    x = ind.iloc[-1]
    atr = float(x['atr'])
    actions, du, raison = [], stop, ''
    mieux = (lambda a, b: b is None or (a > b + 0.005 if sens > 0 else a < b - 0.005))
    if stop is None:
        actions.append("STOP MANQUANT : vérifier d'abord avec get_orders (status all, nested true, depuis la date d'entrée ; un stop « held » "
                       "n'apparaît pas avec status open), puis le placer tout de suite")
        du, raison = stop0, 'stop initial'
    if not repli and (extreme - entree) * sens >= p['be_atr'] * atr0 and mieux(entree, du):
        du, raison = entree, f"gain de {fr(p['be_atr'], 1)} ATR atteint : stop au prix d'entrée"
    if not repli and p['suiveur_atr'] > 0:
        s = extreme - sens * p['suiveur_atr'] * atr
        if mieux(s, du) and (cours - s) * sens > 0:
            du, raison = s, f"stop suiveur à {fr(p['suiveur_atr'], 1)} ATR du meilleur cours ({fr(extreme)} $)"
    if stop is not None and du is not None and mieux(du, stop):
        actions.append(f'Porter le stop de {fr(stop)} à {fr(du)} $ ({raison})')
    if repli:
        n = p['repli_sortie_ma']
        ma = (float(ind['close'].iloc[-(n - 1):].sum()) + cours) / n if seance_en_cours else float(x['ma_s'])
        if (cours - ma) * sens > 0:
            actions.append(f'Sortie en fin de séance : cours {fr(cours)} $ repassé la moyenne {n} séances ({fr(ma)} $)')
    duree = p['repli_duree_max'] if repli else p['duree_max']
    if seances >= duree:
        actions.append(f'Sortie en fin de séance : {seances}e séance sur {duree}')
    if stop is not None and (cours - stop) * sens <= 0:
        actions.append('Cours au-delà du stop : vérifier l\'exécution')
    seuil_be = entree + sens * p['be_atr'] * atr0
    veille = float(ind['close'].iloc[-1])
    return dict(symbole=pos['symbole'], sens='achat' if sens > 0 else 'vente à découvert', quantite=abs(q), cours=round(cours, 2),
                gain_usd=round((cours - entree) * q, 2), gain_R=round((cours - entree) * sens / r, 2) if r else None,
                gain_atr=round((cours - entree) * sens / atr0, 2) if atr0 else None, seuil_stop_a_l_entree=None if repli else round(seuil_be, 2),
                meilleur_cours=round(extreme, 2), atr_du_jour=round(atr, 2), stop_actuel=stop, stop_du=None if du is None else round(du, 2),
                seances=seances, seances_max=duree, ecart_veille_atr=round((cours - veille) / atr, 2) if atr else None,
                risque_usd=round(max(0.0, (cours - (stop if stop is not None else 0.0 if sens > 0 else 2 * cours)) * sens) * abs(q), 2),
                actions=actions or ['Rien à faire'])


def controler(o, positions, tables, ref, p, lim, compte, spy, suivi):
    """Contrôle d'un ordre d'ouverture face à la charte ; calcule stop, objectif et quantité au cours du moment."""
    s, cours = o['symbole'], float(o['cours'])
    sens = 1 if str(o['sens']).lower().startswith('achat') else -1
    limite = float(o.get('prix_limite') or cours)
    famille = o.get('famille') or 'tendance'
    ind, valeur = tables[s], float(compte['valeur'])
    x, n = ind.iloc[-1], p['perf_n']
    cl, rg = classe(s), regime_au_cours(ref, spy)
    a, v, ra, rv = _choix(p)
    controles, refus = [], []

    def test(ok, texte):
        controles.append(('OK : ' if ok else 'NON : ') + texte)
        if not ok:
            refus.append(texte)

    ma_c, ma_l, atr = float(x['ma_c']), float(x['ma_l']), float(x['atr'])
    perf, perf_ref = cours / float(ind['close'].iloc[-n]) - 1, spy / float(ref['close'].iloc[-n]) - 1
    rs, ecart = perf - perf_ref, (cours - ma_c) / atr
    permis = a if sens > 0 else v
    if famille == 'repli':
        permis = p['repli_achats'] if sens > 0 else p['repli_ventes']
    sens_ok = permis == 'tous' or (permis == 'actions' and cl == 'action') or (permis == 'etf' and cl == 'etf')
    test(sens_ok, f"{'achat' if sens > 0 else 'vente à découvert'} d'{'un ETF' if cl == 'etf' else 'une action'}, famille {famille} : réglage « {permis} »")
    filtre = (p['regime_repli'] if famille == 'repli' else ra) if sens > 0 else rv
    regime_ok = {'aucun': True, 'hors_baissier': rg != 'baissier', 'haussier': rg == 'haussier', 'baissier': rg == 'baissier',
                 'baissier_neutre': rg != 'haussier'}[filtre]
    test(regime_ok, f"régime {rg} (SPY {fr(spy)} $ ; moyennes {fr(ref['ma_c'].iloc[-1])} et {fr(ref['ma_l'].iloc[-1])}), filtre « {filtre} »")
    if famille == 'tendance':
        test((cours - ma_c) * sens > 0 and (cours - ma_l) * sens > 0,
             f"cours {fr(cours)} $ {'au-dessus' if sens > 0 else 'au-dessous'} des moyennes {p['ma_court']} ({fr(ma_c)}) et {p['ma_long']} séances ({fr(ma_l)})")
        if sens > 0 or cl == 'action':
            test(rs * sens >= p['rs_min'], f"écart avec SPY sur {n} séances {fr(100 * rs, 1)} points (seuil {fr(100 * p['rs_min'] * sens, 1)})")
        test(ecart * sens <= p['ext_max_atr'], f"distance à la moyenne {p['ma_court']} : {fr(abs(ecart), 2)} ATR (maximum {fr(p['ext_max_atr'], 1)})")
    else:
        test((cours - float(x['ma_t'])) * sens > 0, f"cours {fr(cours)} $ et moyenne {p['repli_ma']} séances ({fr(x['ma_t'])})")
        test(x['rsi'] < p['repli_rsi_achat'] if sens > 0 else x['rsi'] > p['repli_rsi_vente'], f"RSI {p['repli_rsi_n']} séances {fr(x['rsi'], 1)} à la dernière clôture")
    deja = [q for q in positions if q['symbole'] == s]
    test(not deja, 'pas déjà en portefeuille')
    jr = o.get('seances_avant_resultats')
    if jr is not None:
        test(int(jr) > lim['seances_resultats'], f"résultats dans {int(jr)} séances (il en faut plus de {lim['seances_resultats']})")
    elif cl == 'action':
        controles.append('À VÉRIFIER : date des prochains résultats non fournie')
    perte = float(compte['valeur']) / float(compte['veille']) - 1 if compte.get('veille') else 0.0
    test(perte > -lim['perte_jour_max'], f"résultat du jour {pc(perte)} (nouvelles entrées interdites sous {pc(-lim['perte_jour_max'], 0)})")
    conviction = str(o.get('conviction') or 'moyenne').lower()
    test(conviction in ('moyenne', 'forte'), f'conviction {conviction} (une conviction faible ne donne pas d\'ordre)')
    risque = lim['risque_forte'] if conviction == 'forte' else p['risque_position']
    pic = float(compte.get('plus_haut') or 0)
    if pic and valeur / pic - 1 <= -lim['baisse_max']:
        risque /= 2
        controles.append(f"Risque divisé par deux : compte à {pc(valeur / pic - 1)} de son plus haut")
    dist = (p['repli_stop_atr'] if famille == 'repli' else p['stop_atr']) * atr
    stop = cours - sens * dist
    objectif = cours + sens * p['objectif_atr'] * atr if famille == 'tendance' and p['objectif_atr'] > 0 else None
    # quantité : la plus petite de celles que permet chaque plafond
    ouvert = sum(l['risque_usd'] for l in suivi)
    brut = sum(abs(float(q['quantite']) * float(q['cours'])) for q in positions)
    net = sum(float(q['quantite']) * float(q['cours']) for q in positions)
    plafond = p['plafond_etf'] if cl == 'etf' else p['plafond_action']
    marge_net = (lim['net_max'] * valeur - net) if sens > 0 else (net - lim['net_min'] * valeur)
    bornes = {'risque par position': risque * valeur / dist, f'plafond de {pc(plafond, 0)} par ligne': plafond * valeur / limite,
              'risque total': max(0.0, p['risque_total_max'] * valeur - ouvert) / dist, 'exposition brute': max(0.0, p['brut_max'] * valeur - brut) / limite,
              'exposition nette': max(0.0, marge_net) / limite}
    if o.get('theme'):
        r_theme = sum(l['risque_usd'] for l, q in zip(suivi, positions) if q.get('theme') == o['theme'])
        bornes[f"risque du thème « {o['theme']} »"] = max(0.0, lim['theme_max'] * valeur - r_theme) / dist
    qte = math.floor(min(bornes.values()) + 1e-9)
    frein = min(bornes, key=bornes.get)
    test(len(positions) < p['lignes_max'], f"{len(positions)} lignes ouvertes (maximum {p['lignes_max']})")
    test(qte >= 1, f'quantité permise {qte} (limitée par : {frein})')
    montant = qte * limite
    apres = dict(risque_total=(ouvert + qte * dist) / valeur, brut=(brut + montant) / valeur, net=(net + sens * montant) / valeur)
    return dict(verdict='OK' if not refus else 'REFUS', raisons=refus, controles=controles, symbole=s, sens='achat' if sens > 0 else 'vente à découvert',
                quantite=qte, quantite_limitee_par=frein, prix_limite=round(limite, 2), stop=round(stop, 2), objectif=None if objectif is None else round(objectif, 2),
                atr=round(atr, 2), montant=round(montant, 2), taille=round(montant / valeur, 4), risque_usd=round(qte * dist, 2),
                risque=round(qte * dist / valeur, 5), apres_l_ordre={k: round(z, 4) for k, z in apres.items()})


def main(f_entree, f_sortie, jusqua=None):
    e = json.load(open(f_entree, encoding='utf-8'))
    version, p = reglages(e['reglages'])
    lim = dict(LIMITES, **(e.get('limites') or {}))
    positions, o, spy = [dict(q) for q in e.get('positions') or []], e.get('ordre'), float(e['spy'])
    for q in positions:
        for cle, source in (('cours', 'cours'), ('stop', 'stops'), ('extreme', 'extremes')):
            if q['symbole'] in (e.get(source) or {}):
                q[cle] = e[source][q['symbole']]
        if q.get('cours') in (None, ''):
            raise ValueError(f"{q['symbole']} : dernier cours manquant (« cours »)")
    ref = indicateurs(serie(REFERENCE, jusqua), p)
    symboles = {q['symbole'] for q in positions} | ({o['symbole']} if o else set())
    series, tables, absents = {}, {}, []
    for s in sorted(symboles):
        try:
            series[s] = serie(s, jusqua)
            tables[s] = indicateurs(series[s], p)
            if tables[s].index[-1] != ref.index[-1]:
                absents.append(f'{s} : dernière séance {tables[s].index[-1].date()}')
        except Exception as x:  # noqa: BLE001
            absents.append(f'{s} : {x}')
    if any(q['symbole'] not in tables for q in positions) or (o and o['symbole'] not in tables):
        raise RuntimeError('cours indisponibles : ' + ' ; '.join(absents))
    ny = pd.Timestamp(e['heure_new_york']) if e.get('heure_new_york') else pd.Timestamp.now(tz='America/New_York').tz_localize(None)
    en_cours = bool(e.get('seance_ouverte', ny.weekday() < 5 and ref.index[-1] < ny.normalize() and (9, 30) <= (ny.hour, ny.minute) < (16, 15)))
    suivi = []
    for q in positions:
        pp, v, remarque = (p, str(version), '') if e.get('regles_communes') else regles_de(q, version, p)
        if remarque:
            absents.append(remarque)
        suivi.append(dict(suivre(q, tables[q['symbole']] if pp is p else indicateurs(series[q['symbole']], pp), pp, en_cours), charte=v))
    valeur = float(e['compte']['valeur'])
    totaux = dict(lignes=len(positions), risque_ouvert=round(sum(l['risque_usd'] for l in suivi) / valeur, 5),
                  brut=round(sum(abs(float(q['quantite']) * float(q['cours'])) for q in positions) / valeur, 4),
                  net=round(sum(float(q['quantite']) * float(q['cours']) for q in positions) / valeur, 4), regime=regime_au_cours(ref, spy))
    sortie = dict(version=version, seance=str(ref.index[-1].date()), suivi=suivi, totaux=totaux, donnees_a_verifier=absents)
    lignes = [f"Charte v{version}, clôtures du {ref.index[-1].date()}, régime {totaux['regime']} au cours de SPY {fr(spy)} $ ; risque ouvert "
              f"{pc(totaux['risque_ouvert'])}, brut {pc(totaux['brut'], 1)}, net {pc(totaux['net'], 1)}"]
    for l in suivi:
        ancienne = '' if l['charte'] == str(version) else f", règles de la charte v{l['charte']}"
        lignes.append(f"{l['symbole']} ({l['sens']}{ancienne}) : {fr(l['cours'])} $, {fr(l['gain_R'])} R, séance {l['seances']}/{l['seances_max']}, stop "
                      f"{fr(l['stop_actuel']) if l['stop_actuel'] is not None else 'ABSENT'} : " + ' ; '.join(l['actions']))
    if o:
        c = controler(o, positions, tables, ref, p, lim, e['compte'], spy, suivi)
        sortie['ordre'] = c
        lignes.append(f"ORDRE {c['sens']} {c['symbole']} : {c['verdict']}" + (' — conditions non remplies : ' + ' ; '.join(c['raisons']) if c['raisons'] else
                      f" — {c['quantite']} titres à {fr(c['prix_limite'])} $ au plus ({pc(c['taille'], 1)} du compte), stop {fr(c['stop'])} $, "
                      + (f"objectif {fr(c['objectif'])} $, " if c['objectif'] is not None else 'pas d\'objectif, ') + f"risque {fr(c['risque_usd'], 0)} $ ({pc(c['risque'])})"))
    if absents:
        lignes.append('Données à vérifier : ' + ' ; '.join(absents))
    sortie['texte'] = '\n'.join(lignes)
    json.dump(sortie, open(f_sortie, 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    print(sortie['texte'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else 'regles.json', sys.argv[3] if len(sys.argv) > 3 else None)
