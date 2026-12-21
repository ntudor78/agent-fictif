#!/usr/bin/env python3
"""Bilan quotidien de l'agent fictif : calcule la ligne de l'onglet « Performance » (colonnes A à W).

Le programme fait tous les calculs ; l'agent rassemble les données, vérifie le résultat et n'écrit
lui-même que la remarque (colonne X).

    python3 bilan.py entree.json sortie.json

entree.json, préparé par l'agent :
  date            séance (AAAA-MM-JJ, date de New York)
  fin_de_mois     true si c'est la dernière séance du mois (get_calendar)
  parametres      'Paramètres'!A1:B40, tel que get_values le donne
  dates_valeurs   'Performance'!A2:B1000, tel quel
  cumuls          'Performance'!J2:M1000, tel quel (mêmes lignes que dates_valeurs)
  compte          {"valeur": valeur du compte à la clôture de la séance (get_portfolio_history, 1D),
                   "liquidites": liquidités (cash)}
  positions       positions à la clôture : [{"symbole", "quantite" (négative pour une vente à découvert),
                  "classe" (us_equity, us_option ou crypto), "cloture" (facultatif pour une action ou un ETF)}]
  executions      exécutions de la séance : [{"symbole", "classe", "quantite", "prix", "petite_capi" (facultatif)}]
  frais_alpaca    frais facturés par Alpaca pour les exécutions de la séance
  dividendes      dividendes de la séance (reçus : positifs ; payés sur une vente à découvert : négatifs)
  realise         résultat réalisé des positions closes pendant la séance (onglet Décisions)
  eurusd_bce      taux de référence de la BCE pour la séance, en dollars pour 1 euro
  spy_cloture     facultatif : clôture de SPY ; sinon Yahoo Finance

Les clôtures manquantes viennent de Yahoo Finance : clôture officielle de la séance, sans ajustement des
dividendes. sortie.json : {"deja_presente", "ligne" (A à W), "telegram", "controles", "details"}.
"""
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

NY = ZoneInfo('America/New_York')
HOTES_YAHOO = ('query1.finance.yahoo.com', 'query2.finance.yahoo.com')
RETENUE_DIV_US = 0.022  # points de retenue américaine non imputables sur les dividendes


def nombre(v):
    """« 1 234,56 », « -0,43% », « −5 » ou un nombre JSON ; None si vide ou illisible."""
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    t = ''.join(ch for ch in str(v if v is not None else '') if not ch.isspace())
    t = t.replace(',', '.').replace('\u2212', '-').replace('$', '').replace('€', '')
    if not t:
        return None
    pc = t.endswith('%')
    try:
        x = float(t[:-1] if pc else t)
    except ValueError:
        return None
    return x / 100 if pc else x


def _cle_parametre(libelle):
    l = str(libelle).strip().lower()
    if l.startswith('capital de départ (usd)'):
        return 'capital'
    if l.startswith('eur/usd de départ'):
        return 'eur_depart'
    if l.startswith('objectif mensuel'):
        return 'objectif'
    if l.startswith('pfu'):
        return 'pfu'
    if 'glissement' in l and 'crypto' in l:
        return 'gl_crypto'
    if 'glissement' in l and ('petite' in l or 'option' in l):
        return 'gl_petites'
    if 'glissement' in l and 'action' in l:
        return 'gl_liquide'
    if 'taux' in l and 'marge' in l:
        return 'taux_marge'
    if l.startswith('spy au lancement'):
        return 'spy_lancement'
    return None


def lire_parametres(lignes):
    p = {}
    for l in lignes or []:
        if len(l) >= 2:
            k = _cle_parametre(l[0])
            if k and k not in p:
                p[k] = nombre(l[1])
    attendus = ('capital', 'eur_depart', 'objectif', 'pfu', 'gl_liquide', 'gl_petites', 'gl_crypto',
                'taux_marge', 'spy_lancement')
    manquants = [k for k in attendus if p.get(k) is None]
    if manquants:
        raise ValueError('paramètres absents ou illisibles : ' + ', '.join(manquants))
    return p


def lire_historique(dates_valeurs, cumuls):
    hist = []
    cumuls = cumuls or []
    for i, l in enumerate(dates_valeurs or []):
        if not l or not str(l[0]).strip():
            continue
        d = date.fromisoformat(str(l[0]).strip()[:10])
        v = nombre(l[1]) if len(l) > 1 else None
        if v is None:
            raise ValueError(f'Performance : valeur du compte illisible le {d}')
        c = cumuls[i] if i < len(cumuls) else []
        j, k, li, m = (nombre(c[x]) if len(c) > x else None for x in range(4))
        hist.append(dict(date=d, valeur=v, pv=j or 0.0, couts=k or 0.0, impot=li or 0.0, net=m or 0.0))
    dates = [h['date'] for h in hist]
    doublons = sorted({d.isoformat() for d in dates if dates.count(d) > 1})
    if doublons:
        raise ValueError('Performance : séances en double ' + ', '.join(doublons))
    if dates != sorted(dates):
        raise ValueError('Performance : séances dans le désordre')
    return hist


def cloture_yahoo(symbole, jour, essais=3):
    """Clôture officielle d'une séance (sans ajustement des dividendes), depuis Yahoo Finance."""
    p1 = int(datetime(jour.year, jour.month, jour.day, tzinfo=timezone.utc).timestamp()) - 7 * 86400
    chemin = (f'/v8/finance/chart/{symbole.replace(".", "-")}?period1={p1}&period2={p1 + 10 * 86400}'
              '&interval=1d')
    derniere = 'aucune réponse'
    for k in range(essais):
        try:
            req = urllib.request.Request('https://' + HOTES_YAHOO[k % 2] + chemin,
                                         headers={'User-Agent': 'Mozilla/5.0 (recherche personnelle)'})
            with urllib.request.urlopen(req, timeout=30) as r:
                js = json.loads(r.read().decode('utf-8'))
            res = ((js.get('chart') or {}).get('result') or [None])[0] or {}
            quote = ((res.get('indicators') or {}).get('quote') or [{}])[0]
            for t, c in zip(res.get('timestamp') or [], quote.get('close') or []):
                if c is not None and datetime.fromtimestamp(t, tz=timezone.utc).astimezone(NY).date() == jour:
                    return float(c)
            meta = res.get('meta') or {}
            quand, prix = meta.get('regularMarketTime'), meta.get('regularMarketPrice')
            if quand and prix and datetime.fromtimestamp(quand, tz=timezone.utc).astimezone(NY).date() == jour:
                return float(prix)
            derniere = f'pas de cours le {jour}'
        except urllib.error.HTTPError as e:
            derniere = f'HTTP {e.code}'
            if e.code == 404:
                break
        except Exception as e:  # noqa: BLE001  réseau : on réessaie
            derniere = f'{type(e).__name__}'
        time.sleep(3 * (k + 1))
    raise RuntimeError(f'{symbole} : clôture du {jour} introuvable sur Yahoo ({derniere})')


def _fr(x, dec=2, signe=False):
    t = f'{abs(x):,.{dec}f}'.replace(',', ' ').replace('.', ',')
    if float(t.replace(' ', '').replace(',', '.')) == 0:
        return t
    if x < 0:
        return '−' + t
    return ('+' if signe else '') + t


def _pc(x, dec=2):
    return _fr(x * 100, dec, signe=True) + ' %'


def calculer(e, cloture=cloture_yahoo):
    p = lire_parametres(e.get('parametres'))
    hist = lire_historique(e.get('dates_valeurs'), e.get('cumuls'))
    jour = date.fromisoformat(str(e['date'])[:10])
    controles = []

    if any(h['date'] == jour for h in hist):
        return dict(deja_presente=True, ligne=None, telegram=None, details={},
                    controles=[f'La séance du {jour} a déjà sa ligne dans Performance : rien à ajouter.'])
    if hist and hist[-1]['date'] > jour:
        raise ValueError(f'la dernière ligne de Performance ({hist[-1]["date"]}) est postérieure à la séance {jour}')

    veille = hist[-1] if hist else None
    debut_mois = date(jour.year, jour.month, 1)
    avant_mois = [h for h in hist if h['date'] < debut_mois]
    ref = avant_mois[-1] if avant_mois else None
    valeur_debut_mois = ref['valeur'] if ref else p['capital']
    impot_debut_mois = ref['impot'] if ref and ref['date'].year == jour.year else 0.0

    # cumuls du mois jusqu'à la veille (les dividendes se déduisent du résultat net)
    if veille and (veille['date'].year, veille['date'].month) == (jour.year, jour.month):
        pv_avant, couts_avant = veille['pv'], veille['couts']
        div_avant = veille['net'] - veille['pv'] + veille['couts'] + (veille['impot'] - impot_debut_mois)
    else:
        pv_avant = couts_avant = div_avant = 0.0

    # cumuls de l'année avant ce mois : dernière ligne de chaque mois précédent de la même année
    fins = {}
    for h in hist:
        if h['date'].year == jour.year and h['date'] < debut_mois:
            fins[h['date'].month] = h
    pv_annee_avant = div_annee_avant = impot_prec = 0.0
    for mois in sorted(fins):
        h = fins[mois]
        pv_annee_avant += h['pv']
        div_annee_avant += h['net'] - h['pv'] + h['couts'] + (h['impot'] - impot_prec)
        impot_prec = h['impot']

    # la séance
    glissement = 0.0
    for x in e.get('executions') or []:
        cl = x.get('classe') or 'us_equity'
        taux = (p['gl_crypto'] if cl == 'crypto'
                else p['gl_petites'] if cl == 'us_option' or x.get('petite_capi')
                else p['gl_liquide'])
        glissement += abs(nombre(x['quantite']) * nombre(x['prix'])) * (100 if cl == 'us_option' else 1) * taux
    frais = abs(nombre(e.get('frais_alpaca')) or 0.0)
    dividendes = nombre(e.get('dividendes')) or 0.0
    realise = nombre(e.get('realise')) or 0.0
    valeur = nombre(e['compte']['valeur'])
    liquidites = nombre(e['compte']['liquidites'])
    jours = (jour - veille['date']).days if veille else 1
    interets = max(0.0, -liquidites) * p['taux_marge'] / 360 * jours

    pv_mois = pv_avant + realise
    couts_mois = couts_avant + glissement + frais + interets
    div_mois = div_avant + dividendes
    pv_annee = pv_annee_avant + pv_mois
    div_annee = div_annee_avant + div_mois
    impot = p['pfu'] * max(0.0, pv_annee) + (p['pfu'] + RETENUE_DIV_US) * max(0.0, div_annee)
    net = pv_mois + div_mois - couts_mois - (impot - impot_debut_mois)
    net_pc = net / valeur_debut_mois

    # expositions à la clôture
    longue = courte = 0.0
    positions = e.get('positions') or []
    for pos in positions:
        sym, cl = pos['symbole'], pos.get('classe') or 'us_equity'
        q = abs(nombre(pos['quantite']))
        if nombre(pos['quantite']) < 0 or str(pos.get('cote', '')).lower() == 'short':
            q = -q
        c = nombre(pos.get('cloture'))
        if c is None:
            if cl != 'us_equity':
                raise ValueError(f'{sym} : clôture à fournir pour la classe {cl}')
            c = cloture(sym, jour)
        v = q * c * (100 if cl == 'us_option' else 1)
        if v >= 0:
            longue += v
        else:
            courte -= v
    ecart = valeur - (liquidites + longue - courte)
    if abs(ecart) > 0.005 * valeur:
        controles.append(f'Écart de {_fr(ecart)} $ entre la valeur du compte et liquidités + positions aux '
                         'clôtures : vérifier les quantités, les clôtures et les opérations hors séance.')

    spy = nombre(e.get('spy_cloture'))
    if spy is None:
        spy = cloture('SPY', jour)

    pic, perte_max = p['capital'], 0.0
    for v in [h['valeur'] for h in hist] + [valeur]:
        pic = max(pic, v)
        perte_max = min(perte_max, v / pic - 1)

    taux_bce = nombre(e['eurusd_bce'])
    if not taux_bce or not 0.5 < taux_bce < 2:
        raise ValueError('taux BCE absent ou invraisemblable (dollars pour 1 euro attendus)')
    eur = 1 / taux_bce
    perf = valeur / p['capital'] - 1
    perf_spy = spy / p['spy_lancement'] - 1
    statut = 'En cours'
    if e.get('fin_de_mois'):
        statut = 'Atteint' if net_pc >= p['objectif'] else 'Manqué'

    ligne = [
        jour.isoformat(), round(valeur, 2), round(liquidites, 2), round(longue, 2), round(courte, 2),
        round((longue + courte) / valeur, 4), round(valeur - (veille['valeur'] if veille else p['capital']), 2),
        round(perf, 6), round(valeur / valeur_debut_mois - 1, 6),
        round(pv_mois, 2), round(couts_mois, 2), round(impot, 2), round(net, 2), round(net_pc, 6), statut,
        round(eur, 8), round(valeur * eur, 2), round(valeur * eur / (p['capital'] * p['eur_depart']) - 1, 6),
        round(spy, 2), round(perf_spy, 6), round(perf - perf_spy, 6), round(perte_max, 6), len(positions),
    ]
    jj = jour.strftime('%d/%m')
    telegram = (f'[FICTIF] Bilan du {jj} : {_fr(valeur, 0)} $ ({_pc(perf)} depuis le lancement ; '
                f'mois {_pc(valeur / valeur_debut_mois - 1)}) ; net encaissé du mois {_pc(net_pc)} '
                f'(objectif {_fr(p["objectif"] * 100, 0)} %) ; SPY {_pc(perf_spy)} ; {len(positions)} position'
                f'{"s" if len(positions) > 1 else ""}, levier {_fr((longue + courte) / valeur, 2)} ; '
                f'perte max {_pc(perte_max)}')
    details = dict(glissement=round(glissement, 2), frais_alpaca=round(frais, 2), interets_marge=round(interets, 2),
                   dividendes_mois=round(div_mois, 2), plus_values_annee=round(pv_annee, 2),
                   dividendes_annee=round(div_annee, 2), valeur_debut_mois=round(valeur_debut_mois, 2),
                   ecart_valeur=round(ecart, 2), plus_haut=round(pic, 2))
    return dict(deja_presente=False, ligne=ligne, telegram=telegram, controles=controles, details=details)


def main():
    if len(sys.argv) != 3:
        print('Usage : python3 bilan.py entree.json sortie.json')
        sys.exit(2)
    with open(sys.argv[1], encoding='utf-8') as f:
        entree = json.load(f)
    try:
        sortie = calculer(entree)
    except Exception as e:  # noqa: BLE001
        with open(sys.argv[2], 'w', encoding='utf-8') as f:
            json.dump({'erreur': str(e)}, f, ensure_ascii=False)
        print('Erreur :', e)
        sys.exit(1)
    with open(sys.argv[2], 'w', encoding='utf-8') as f:
        json.dump(sortie, f, ensure_ascii=False, indent=1)
    print(sortie['telegram'] or sortie['controles'][0])
    for c in sortie['controles'] if sortie['telegram'] else []:
        print('Contrôle :', c)


if __name__ == '__main__':
    main()
