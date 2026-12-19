"""Moteur de signaux de l'agent fictif : indicateurs, régime et signaux d'entrée des deux familles.

Famille tendance (charte v1) : achat d'une valeur en tendance haussière et plus forte que SPY, vente à découvert de l'inverse.
Famille repli : achat d'un repli dans une tendance haussière de fond, vente à découvert d'un rebond dans une tendance baissière.

Utilisé à la fois par le test sur le passé (test_charte.py) et par le scanner quotidien (scanner.py).
"""
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- univers
ACTIONS = """AAPL ABBV ABT ACN ADBE AMAT AMD AMGN AMT AMZN ANET AVGO AXP BA BAC BKNG BLK BMY BNY BRK.B C CAT CMCSA
COF COP COST CRM CSCO CVS CVX DE DELL DHR DIS DUK EMR FDX GD GE GEV GILD GM GOOGL GS HD IBM INTC INTU ISRG JNJ JPM
KO LIN LLY LMT LOW LRCX MA MCD MDLZ MDT META MMM MO MRK MS MSFT MU NEE NFLX NOW NVDA ORCL PANW PEP PFE PG PLTR PM
QCOM RTX SBUX SCHW SNDK SO T TMO TMUS TSLA TXN UBER UNH UNP UPS USB V VZ WFC WMT XOM""".split()

ETF = """SPY QQQ IWM DIA MDY XLK XLF XLE XLV XLY XLP XLI XLB XLU XLRE XLC SMH XBI KRE XHB
TLT IEF SHY HYG LQD TIP GLD SLV DBC USO EFA EEM FXI EWJ EWZ INDA VNQ""".split()

REFERENCE = 'SPY'

PARAMS_V1 = dict(
    ma_court=20,            # moyenne 20 séances
    ma_long=50,             # moyenne 10 semaines (50 séances)
    atr_n=14,               # ATR(14), lissage de Wilder
    perf_n=20,              # performance sur 20 séances
    rs_min=0.05,            # écart de performance face à SPY : 5 points
    ext_max_atr=2.5,        # au plus 2,5 ATR de la moyenne 20 séances
    stop_atr=1.5,           # stop à 1,5 ATR de l'entrée
    objectif_atr=3.0,       # objectif à 3 ATR de l'entrée
    be_atr=1.5,             # à +1,5 ATR de gain, stop ramené au prix d'entrée
    duree_max=15,           # sortie au bout de 15 séances
    risque_position=0.0075, # perte au stop : 0,75 % du compte (conviction moyenne)
    plafond_action=0.25,    # 25 % du compte par action
    plafond_etf=0.50,       # 50 % du compte par ETF
    lignes_max=8,
    risque_total_max=0.06,  # somme des pertes aux stops : 6 % du compte
    brut_max=1.50,          # exposition brute de nuit : 150 %
    achats='tous',          # achats permis : tous, actions, etf ou aucun
    ventes='tous',          # ventes à découvert permises : tous, actions, etf ou aucune
    regime_achats='aucun',  # filtre de marché des achats : aucun, hors_baissier ou haussier
    regime_ventes='baissier_neutre',  # régimes où vendre à découvert : baissier_neutre ou baissier
    suiveur_atr=0.0,        # stop suiveur de la famille tendance, en ATR depuis le meilleur cours (0 : aucun)
    repli_achats='aucun',   # achats sur repli en tendance haussière : tous, actions, etf ou aucun
    repli_ventes='aucune',  # ventes à découvert sur rebond en tendance baissière : tous, actions, etf ou aucune
    regime_repli='aucun',   # filtre de marché des achats sur repli : aucun, hors_baissier ou haussier
    repli_ma=200,           # tendance de fond : cours au-dessus (repli) ou au-dessous (rebond) de la moyenne 200 séances
    repli_rsi_n=2,          # RSI sur 2 séances (lissage de Wilder)
    repli_rsi_achat=10.0,   # repli : RSI sous 10
    repli_rsi_vente=90.0,   # rebond : RSI au-dessus de 90
    repli_sortie_ma=5,      # sortie à la clôture qui repasse la moyenne 5 séances
    repli_stop_atr=2.5,     # stop de protection à 2,5 ATR de l'entrée
    repli_duree_max=10,     # sortie au bout de 10 séances
    glissement=0.0005,      # 0,05 % par exécution
    emprunt_annuel=0.005,   # coût d'emprunt des titres vendus à découvert
    interet_marge=0.0675,   # intérêts sur le solde emprunté
)


def classe(symbole):
    return 'etf' if symbole in ETF else 'action'


# ---------------------------------------------------------------- réglages de la charte (onglet Réglages)
# clé : (type, minimum ou choix possibles, maximum)
REGLAGES = {
    'achats': ('choix', ('tous', 'actions', 'etf', 'aucun'), None),
    'ventes': ('choix', ('tous', 'actions', 'etf', 'aucune'), None),
    'regime_achats': ('choix', ('aucun', 'hors_baissier', 'haussier'), None),
    'regime_ventes': ('choix', ('baissier_neutre', 'baissier'), None),
    'ma_court': ('entier', 5, 100), 'ma_long': ('entier', 10, 250), 'atr_n': ('entier', 5, 50), 'perf_n': ('entier', 5, 120),
    'rs_min': ('nombre', 0.0, 0.5), 'ext_max_atr': ('nombre', 0.5, 10.0), 'stop_atr': ('nombre', 0.25, 10.0),
    'objectif_atr': ('nombre', 0.0, 20.0), 'be_atr': ('nombre', 0.25, 50.0), 'duree_max': ('entier', 1, 250),
    'risque_position': ('nombre', 0.0005, 0.05), 'plafond_action': ('nombre', 0.01, 1.0), 'plafond_etf': ('nombre', 0.01, 2.0),
    'lignes_max': ('entier', 1, 40), 'risque_total_max': ('nombre', 0.001, 0.5), 'brut_max': ('nombre', 0.1, 4.0),
    'suiveur_atr': ('nombre', 0.0, 20.0),
    'repli_achats': ('choix', ('aucun', 'tous', 'actions', 'etf'), None),
    'repli_ventes': ('choix', ('aucune', 'tous', 'actions', 'etf'), None),
    'regime_repli': ('choix', ('aucun', 'hors_baissier', 'haussier'), None),
    'repli_ma': ('entier', 20, 250), 'repli_rsi_n': ('entier', 2, 14), 'repli_rsi_achat': ('nombre', 1.0, 50.0),
    'repli_rsi_vente': ('nombre', 50.0, 99.0), 'repli_sortie_ma': ('entier', 2, 50), 'repli_stop_atr': ('nombre', 0.5, 10.0),
    'repli_duree_max': ('entier', 1, 60),
}


def nombre_fr(v):
    """« 0,75 % » donne 0.0075 ; « 1 234,5 » donne 1234.5 ; un nombre reste un nombre ; sinon None."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    t = ''.join(ch for ch in str(v if v is not None else '') if not ch.isspace()).replace(',', '.').replace(chr(0x2212), '-')
    if not t:
        return None
    pc = t.endswith('%')
    try:
        x = float(t[:-1] if pc else t)
    except ValueError:
        return None
    return x / 100 if pc else x


def _cle(texte):
    return str(texte).strip().lower().replace(' ', '_').replace('-', '_')


def valeur_reglage(cle, brut):
    """Valide une valeur ; renvoie (valeur, erreur)."""
    if cle not in REGLAGES:
        return None, f'réglage inconnu « {cle} »'
    genre, a, b = REGLAGES[cle]
    if genre == 'choix':
        v = _cle(brut).replace('é', 'e').replace('è', 'e')
        return (v, None) if v in a else (None, f"{cle} : « {brut} » n'est pas parmi {', '.join(a)}")
    x = nombre_fr(brut)
    if x is None:
        return None, f"{cle} : « {brut} » n'est pas un nombre"
    if genre == 'entier':
        if abs(x - round(x)) > 1e-9:
            return None, f'{cle} : {brut} doit être un nombre entier'
        x = int(round(x))
    if not (a <= x <= b):
        return None, f'{cle} : {brut} hors des bornes ({str(a).replace(".", ",")} à {str(b).replace(".", ",")})'
    return x, None


def lire_reglages(lignes):
    """Lignes de l'onglet Réglages (Paramètre, Valeur, ...) : renvoie (version, paramètres). Lève une erreur claire."""
    p = dict(PARAMS_V1)
    version, erreurs = '', []
    for ligne in lignes or []:
        if not ligne or not str(ligne[0]).strip():
            continue
        cle = _cle(ligne[0])
        brut = ligne[1] if len(ligne) > 1 else ''
        if cle in ('parametre', 'paramètre'):
            continue
        if cle == 'version':
            version = str(brut).strip().lstrip('vV').strip()
            continue
        v, err = valeur_reglage(cle, brut)
        if err:
            erreurs.append(err)
        else:
            p[cle] = v
    if erreurs:
        raise ValueError('Réglages invalides : ' + ' ; '.join(erreurs))
    return version or '?', p


def appliquer_modifs(p, texte):
    """« ventes=aucune ; stop_atr=2 » appliqué aux paramètres p ; renvoie (nouveaux paramètres, erreur)."""
    q, morceaux = dict(p), [m.strip() for m in str(texte or '').replace(chr(10), ';').split(';') if m.strip()]
    if not morceaux:
        return None, 'aucune modification lisible (format attendu : clé=valeur ; clé=valeur)'
    for m in morceaux:
        if '=' not in m:
            return None, f'« {m} » : format attendu clé=valeur'
        cle, brut = (x.strip() for x in m.split('=', 1))
        v, err = valeur_reglage(_cle(cle), brut)
        if err:
            return None, err
        q[_cle(cle)] = v
    return q, None


def _choix(p):
    """Choix normalisés (les anciennes valeurs True/False des variantes restent comprises)."""
    a = p.get('achats', 'tous')
    v = p.get('ventes', 'tous')
    v = 'tous' if v is True else 'aucune' if v is False else v
    ra = p.get('regime_achats', 'aucun')
    ra = 'hors_baissier' if ra is True else 'aucun' if (ra is False or ra is None) else ra
    rv = p.get('regime_ventes', 'baissier_neutre')
    return a, v, ra, rv


# ---------------------------------------------------------------- données
HOTES_YAHOO = ('query1.finance.yahoo.com', 'query2.finance.yahoo.com')
SOURCE = 'Yahoo Finance (cours quotidiens ajustés des divisions et des dividendes)'


def symbole_yahoo(symbole):
    return symbole.replace('.', '-')


def _cloture_passee_depuis(instant_utc):
    """Vrai si une clôture américaine (16 h 15, heure de New York) a eu lieu depuis cet instant."""
    ny = pd.Timestamp.now(tz='America/New_York')
    borne = ny.normalize() + pd.Timedelta(hours=16, minutes=15)
    if ny < borne:
        borne -= pd.Timedelta(days=1)
    return pd.Timestamp(instant_utc, unit='s', tz='UTC') < borne


def _telecharger_yahoo(symbole, debut, essais):
    p1 = int(pd.Timestamp(debut or '2000-01-01', tz='UTC').timestamp())
    p2 = int(time.time()) + 86400
    chemin = (f'/v8/finance/chart/{symbole_yahoo(symbole)}?period1={p1}&period2={p2}'
              '&interval=1d&events=div%7Csplit&includeAdjustedClose=true')
    derniere = 'aucune réponse'
    for k in range(essais):
        hote = HOTES_YAHOO[k % len(HOTES_YAHOO)]
        try:
            req = urllib.request.Request('https://' + hote + chemin,
                                         headers={'User-Agent': 'Mozilla/5.0 (recherche personnelle)'})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode('utf-8'))
        except urllib.error.HTTPError as e:
            derniere = f'HTTP {e.code}'
            if e.code == 404:
                break
            attente = 5 * (k + 1)
            if e.code == 429:  # trop de requêtes : on respecte le délai demandé
                try:
                    attente = min(60, int(e.headers.get('Retry-After') or attente))
                except ValueError:
                    pass
            time.sleep(attente)
        except Exception as e:  # noqa: BLE001  réseau : on réessaie
            derniere = type(e).__name__
            time.sleep(2 * (k + 1))
    raise RuntimeError(f'{symbole} : téléchargement impossible ({derniere})')


def _tableau_yahoo(symbole, js):
    chart = js.get('chart') or {}
    res = chart.get('result') or []
    if not res or not res[0].get('timestamp'):
        raise RuntimeError(f'{symbole} : réponse inattendue de Yahoo ({str(chart.get("error"))[:80]})')
    r = res[0]
    q = r['indicators']['quote'][0]
    dates = (pd.to_datetime(r['timestamp'], unit='s', utc=True).tz_convert('America/New_York')
             .normalize().tz_localize(None))
    df = pd.DataFrame({c: q.get(c) for c in ('open', 'high', 'low', 'close', 'volume')}, index=dates, dtype=float)
    adj = (r['indicators'].get('adjclose') or [{}])[0].get('adjclose')
    # la nuit qui suit une séance, Yahoo laisse sa clôture vide : on la reprend du résumé (meta) si c'est bien ce jour-là
    meta = r.get('meta') or {}
    prix, quand = meta.get('regularMarketPrice'), meta.get('regularMarketTime')
    if len(df) and pd.isna(df['close'].iloc[-1]) and prix and quand:
        jour = pd.Timestamp(quand, unit='s', tz='UTC').tz_convert('America/New_York').normalize().tz_localize(None)
        if jour == df.index[-1]:
            df.iloc[-1, df.columns.get_loc('close')] = float(prix)
    if adj is not None:  # cours ajustés des dividendes (les divisions le sont déjà)
        facteur = pd.Series(adj, index=dates, dtype=float) / df['close']
        if len(facteur) and pd.isna(facteur.iloc[-1]):
            facteur.iloc[-1] = 1.0  # dernière séance : aucun dividende après elle, donc pas d'ajustement
        for c in ('open', 'high', 'low', 'close'):
            df[c] = df[c] * facteur
    df.index.name = 'date'
    df = df[~df.index.duplicated(keep='last')].dropna(subset=['open', 'high', 'low', 'close'])
    ny = pd.Timestamp.now(tz='America/New_York')
    if len(df) and df.index[-1] == ny.normalize().tz_localize(None) and (ny.hour, ny.minute) < (16, 15):
        df = df.iloc[:-1]  # séance du jour pas encore close
    return df


def charger(symbole, dossier='donnees', debut=None, frais_max_heures=12, essais=3):
    """Cours quotidiens (ouverture, haut, bas, clôture, volume) depuis Yahoo Finance, avec cache disque.

    Le cache est refait dès qu'une clôture a eu lieu depuis son écriture.
    """
    os.makedirs(dossier, exist_ok=True)
    chemin = os.path.join(dossier, symbole.replace('.', '-') + '.csv')
    if (os.path.exists(chemin) and time.time() - os.path.getmtime(chemin) < frais_max_heures * 3600
            and not _cloture_passee_depuis(os.path.getmtime(chemin))):
        df = pd.read_csv(chemin, index_col='date', parse_dates=['date'])
    else:
        df = _tableau_yahoo(symbole, _telecharger_yahoo(symbole, debut, essais))
        if df.empty:
            raise RuntimeError(f'{symbole} : aucune séance reçue')
        df.to_csv(chemin)
    df = df.sort_index()[['open', 'high', 'low', 'close', 'volume']].astype(float)
    df = df[(df['close'] > 0) & (df['high'] >= df['low'])]
    return df


def charger_univers(symboles, dossier='donnees', debut=None, pause=0.4, journal=print):
    donnees, erreurs = {}, {}
    for s in symboles:
        try:
            donnees[s] = charger(s, dossier, debut)
        except Exception as e:  # noqa: BLE001
            erreurs[s] = str(e)
        time.sleep(pause)
    if journal:
        journal(f'{len(donnees)} séries chargées, {len(erreurs)} en erreur')
    return donnees, erreurs


# ---------------------------------------------------------------- indicateurs
def indicateurs(df, p=PARAMS_V1):
    out = df.copy()
    c, h, l = out['close'], out['high'], out['low']
    out['ma_c'] = c.rolling(p['ma_court']).mean()
    out['ma_l'] = c.rolling(p['ma_long']).mean()
    prec = c.shift(1)
    tr = pd.concat([h - l, (h - prec).abs(), (l - prec).abs()], axis=1).max(axis=1)
    out['atr'] = tr.ewm(alpha=1 / p['atr_n'], adjust=False, min_periods=p['atr_n']).mean()
    out['perf'] = c / c.shift(p['perf_n']) - 1
    out['ma_t'] = c.rolling(p.get('repli_ma', 200)).mean()
    out['ma_s'] = c.rolling(p.get('repli_sortie_ma', 5)).mean()
    n = p.get('repli_rsi_n', 2)
    d = c.diff()
    hausse = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    baisse = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    out['rsi'] = 100 - 100 / (1 + hausse / baisse)
    return out


def regime(ref):
    """Régime du marché d'après SPY : baissier sous les deux moyennes, haussier au-dessus des deux."""
    c = ref['close']
    bas = (c < ref['ma_c']) & (c < ref['ma_l'])
    haut = (c > ref['ma_c']) & (c > ref['ma_l'])
    r = pd.Series('neutre', index=ref.index)
    r[bas] = 'baissier'
    r[haut] = 'haussier'
    r[ref['ma_l'].isna()] = None
    return r


def signaux(ind, ref_ind, reg, symbole, p=PARAMS_V1):
    """Signaux à la clôture : +1 achat, -1 vente à découvert, 0 rien ; score de classement."""
    x = ind.join(ref_ind[['perf']].rename(columns={'perf': 'perf_ref'}), how='left')
    x['regime'] = reg.reindex(x.index)
    c, ext = x['close'], p['ext_max_atr'] * x['atr']
    rs = x['perf'] - x['perf_ref']
    a, v, ra, rv = _choix(p)
    cl = classe(symbole)
    achat = (c > x['ma_c']) & (c > x['ma_l']) & (rs >= p['rs_min']) & ((c - x['ma_c']) <= ext)
    if ra == 'haussier':
        achat &= x['regime'] == 'haussier'
    elif ra == 'hors_baissier':
        achat &= x['regime'].isin(['haussier', 'neutre'])
    if not (a == 'tous' or (a == 'actions' and cl == 'action') or (a == 'etf' and cl == 'etf')):
        achat &= False
    court = (c < x['ma_c']) & (c < x['ma_l']) & ((x['ma_c'] - c) <= ext)
    court &= x['regime'] == 'baissier' if rv == 'baissier' else x['regime'].isin(['baissier', 'neutre'])
    if cl == 'action':
        court &= rs <= -p['rs_min']
    if not (v == 'tous' or (v == 'actions' and cl == 'action') or (v == 'etf' and cl == 'etf')):
        court &= False
    sig = pd.Series(0, index=x.index)
    sig[achat.fillna(False)] = 1
    sig[court.fillna(False)] = -1
    sig[x[['ma_l', 'atr', 'perf', 'perf_ref']].isna().any(axis=1)] = 0
    score = rs.abs()
    return sig, score, rs


def signaux_repli(ind, ref_ind, reg, symbole, p=PARAMS_V1):
    """Famille repli : +1 achat d'un repli en tendance haussière, -1 vente à découvert d'un rebond en tendance baissière.

    Renvoie le signal et le score de classement : l'écart de performance avec SPY, dans le sens du signal.
    """
    x = ind.join(ref_ind[['perf']].rename(columns={'perf': 'perf_ref'}), how='left')
    x['regime'] = reg.reindex(x.index)
    c, rs = x['close'], x['perf'] - x['perf_ref']
    rv = _choix(p)[3]
    cl = classe(symbole)

    def permis(choix):
        return choix == 'tous' or (choix == 'actions' and cl == 'action') or (choix == 'etf' and cl == 'etf')

    achat = (c > x['ma_t']) & (x['rsi'] < p.get('repli_rsi_achat', 10.0))
    ra = p.get('regime_repli', 'aucun')
    if ra == 'haussier':
        achat &= x['regime'] == 'haussier'
    elif ra == 'hors_baissier':
        achat &= x['regime'].isin(['haussier', 'neutre'])
    if not permis(p.get('repli_achats', 'aucun')):
        achat &= False
    court = (c < x['ma_t']) & (x['rsi'] > p.get('repli_rsi_vente', 90.0))
    court &= x['regime'] == 'baissier' if rv == 'baissier' else x['regime'].isin(['baissier', 'neutre'])
    if not permis(p.get('repli_ventes', 'aucune')):
        court &= False
    sig = pd.Series(0, index=x.index)
    sig[achat.fillna(False)] = 1
    sig[court.fillna(False)] = -1
    sig[x[['ma_t', 'ma_s', 'rsi', 'atr']].isna().any(axis=1)] = 0
    score = (rs * sig).fillna(0.0)
    return sig, score
