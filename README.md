# agent-fictif

Programmes de l'agent de trading fictif (compte Alpaca Paper Trading, argent simulé). Aucun identifiant, aucune donnée personnelle, aucun ordre :
les tâches planifiées téléchargent ces fichiers, vérifient leur empreinte et les exécutent.

| Fichier | Rôle | Utilisé par |
|---|---|---|
| `moteur.py` | Cours (Yahoo Finance), indicateurs, régime, signaux, réglages de la charte | tous |
| `test_charte.py` | Simulation de la charte sur le passé, séance par séance | laboratoire, robustesse, témoin |
| `scanner.py` | Signaux de la dernière clôture | scanner (8 h 50) |
| `temoin.py` | Portefeuille témoin : la charte appliquée sans jugement, et 400 tirages au hasard | scanner (8 h 50) |
| `bilan.py` | Ligne quotidienne de l'onglet Performance | préparation (10 h 10) |
| `regles.py` | Stops à remonter, sorties, contrôle d'un ordre avant envoi | sentinelle, séance |
| `labo.py` | Charte et propositions testées depuis 2016, règle d'adoption | laboratoire (vendredi) |
| `robustesse.py` | Hasard, essais multiples, réglages voisins, coûts doublés, séries de 30 positions, sans les 10 plus fortes hausses ; sa dernière colonne fait partie de la règle d'adoption (26/12/2026) | laboratoire (vendredi), lu par la revue du samedi |

Essais, sans réseau : `python3 test_programmes.py` et `python3 test_bilan.py`. Toute modification change une empreinte : la mettre à jour dans les
consignes des tâches qui utilisent le fichier.
