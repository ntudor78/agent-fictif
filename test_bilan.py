"""Vérifie que bilan.py retrouve les lignes de Performance du 15 au 18/12/2026 (sans réseau).

    python3 test_bilan.py
"""
import bilan

PARAMETRES = [
    ['Paramètre', 'Valeur'], ['Capital de départ (USD)', '100000'],
    ['EUR/USD de départ (€ pour 1 $)', '0,93170595'], ['Objectif mensuel', '10%'],
    ['PFU (impôt théorique)', '31,40%'], ['Glissement estimé — actions et ETF liquides', '0,05%'],
    ['Glissement estimé — petites capitalisations et options', '0,50%'],
    ['Glissement estimé — cryptomonnaies', '0,20%'], ["Taux d'intérêt de marge Alpaca (annuel)", '0,0675'],
    ['SPY au lancement ($)', '693,8'],
]

# lignes de l'onglet Performance (B à W), telles que le Sheet les tient après les corrections du 21/12/2026
ATTENDU = {
    '2026-12-15': [100012.59, 68131.79, 59590.36, 27709.56, 0.8729, 12.59, 0.000126, 0.000126, 0, 44.45, 0,
                   -44.45, -0.000445, 'En cours', 0.93170595, 93182.33, 0.000126, 688.57, -0.007538, 0.007664, 0, 3],
    '2026-12-16': [99700.32, 54948.33, 72674.31, 27922.32, 1.009, -312.27, -0.002997, -0.002997, 0, 51.05, 0,
                   -51.05, -0.000511, 'En cours', 0.93423, 93143.05, -0.000296, 696.15, 0.003387, -0.006384,
                   -0.003122, 4],
    '2026-12-17': [99202.37, 101875.6, 25935.97, 28609.2, 0.55, -497.95, -0.008, -0.008, -817.8, 75.49, 0,
                   -893.29, -0.0089, 'En cours', 0.9336, 92617.28, -0.005939, 719.07, 0.0364, -0.0444, -0.0081, 3],
    '2026-12-18': [99571.13, 73194.43, 26376.7, 0, 0.26, 368.76, -0.0043, -0.0043, -1569.71, 89.84, 0, -1659.55,
                   -0.0166, 'En cours', 0.9342, 93022.36, -0.001591, 727.31, 0.0483, -0.0526, -0.0081, 2],
}

SEANCES = [
    dict(date='2026-12-15', compte={'valeur': 100012.59, 'liquidites': 68131.79},
         positions=[dict(symbole='META', quantite=18, cloture=657.72), dict(symbole='TLT', quantite=580, cloture=82.33),
                    dict(symbole='IWM', quantite=-108, cloture=256.57)],
         executions=[dict(symbole='META', quantite=18, prix=669.49), dict(symbole='IWM', quantite=108, prix=258.60),
                     dict(symbole='TLT', quantite=580, prix=82.32)],
         frais_alpaca=0.59, realise=0, eurusd_bce=1.0733, spy_cloture=688.57),
    dict(date='2026-12-16', compte={'valeur': 99700.32, 'liquidites': 54948.33},
         positions=[dict(symbole='META', quantite=18, cloture=677.91), dict(symbole='TLT', quantite=580, cloture=81.64),
                    dict(symbole='IBM', quantite=49, cloture=267.77), dict(symbole='IWM', quantite=-108, cloture=258.54)],
         executions=[dict(symbole='IBM', quantite=49, prix=269.05)],
         frais_alpaca=0.01, realise=0, eurusd_bce=1.0704, spy_cloture=696.15),
    dict(date='2026-12-17', compte={'valeur': 99202.37, 'liquidites': 101875.60},
         positions=[dict(symbole='META', quantite=18, cloture=703.41), dict(symbole='IBM', quantite=49, cloture=270.91),
                    dict(symbole='IWM', quantite=-108, cloture=264.90)],
         executions=[dict(symbole='TLT', quantite=580, prix=80.91)],
         frais_alpaca=0.98, realise=-817.80, eurusd_bce=1.0711, spy_cloture=719.07),
    dict(date='2026-12-18', compte={'valeur': 99571.13, 'liquidites': 73194.43},
         positions=[dict(symbole='META', quantite=18, cloture=712.46), dict(symbole='IBM', quantite=49, cloture=276.58)],
         executions=[dict(symbole='IWM', quantite=44, prix=265.55), dict(symbole='IWM', quantite=62, prix=265.57),
                     dict(symbole='IWM', quantite=1, prix=265.59), dict(symbole='IWM', quantite=1, prix=265.58)],
         frais_alpaca=0.01, realise=-751.91, eurusd_bce=1.0704, spy_cloture=727.31),
]


def sans_reseau(symbole, jour):
    raise AssertionError(f'appel réseau inattendu pour {symbole}')


def main():
    dates_valeurs, cumuls, erreurs = [], [], []
    for s in SEANCES:
        entree = dict(s, parametres=PARAMETRES, dates_valeurs=list(dates_valeurs), cumuls=list(cumuls))
        sortie = bilan.calculer(entree, cloture=sans_reseau)
        ligne = sortie['ligne']
        for col, (obtenu, attendu) in enumerate(zip(ligne[1:], ATTENDU[s['date']]), start=1):
            lettre = chr(ord('A') + col)
            if isinstance(attendu, str):
                ok = obtenu == attendu
            elif lettre == 'F':
                tol = 0.0051  # levier arrondi à 2 décimales dans le Sheet les 17 et 18/12
                ok = abs(obtenu - attendu) <= tol
            else:
                tol = 0.011 if abs(attendu) >= 1 else 0.00006 + 1e-9
                ok = abs(obtenu - attendu) <= tol
            if not ok:
                erreurs.append(f'{s["date"]} colonne {lettre} : obtenu {obtenu}, attendu {attendu}')
        assert not sortie['controles'], sortie['controles']
        print(sortie['telegram'])
        # la ligne écrite devient l'historique de la séance suivante
        dates_valeurs.append([ligne[0], ligne[1]])
        cumuls.append(ligne[9:13])
    # une séance déjà présente n'est jamais réécrite
    entree = dict(SEANCES[-1], parametres=PARAMETRES, dates_valeurs=dates_valeurs, cumuls=cumuls)
    assert bilan.calculer(entree, cloture=sans_reseau)['deja_presente']
    if erreurs:
        print('\n'.join(erreurs))
        raise SystemExit(1)
    print('OK : les 4 séances du 15 au 18/12/2026 sont retrouvées.')


if __name__ == '__main__':
    main()
