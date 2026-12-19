# Architecture technique — IND-2

Le notebook contient les fonctions de préparation, d’entraînement et d’évaluation nécessaires à sa relecture. Les modules Python fournissent des commandes pour relancer des expériences ciblées. Le lanceur exécute une copie du notebook dans un noyau Jupyter et un dossier de sortie isolés.

```mermaid
flowchart LR
    Data["Fenêtres CWRU, MFPT, XJTU-SY et PRONOSTIA"] --> Notebook["Notebook Jupyter"]
    Data --> Modules["Modules Python d’expérience"]
    Notebook --> Outputs["Checkpoints, prédictions et scores"]
    Modules --> Outputs
    Outputs --> Audit["Recalcul et audit par identifiant"]
    References["Tables numériques de référence"] --> Audit
    Outputs --> Reports["Tableaux et figures locaux dans reports/"]
```

| Composant | Rôle |
| --- | --- |
| Notebook et `executer_notebook.py` | Rejouent le protocole et les visualisations. Le lanceur fixe le mode de lecture ou de réentraînement et enregistre une copie exécutée. |
| `extensions/acquisitions.py`, `extensions/diagnostic.py`, `extensions/mfpt_cible.py` | Séparent les acquisitions et comparent le diagnostic historique, le transfert et l’apprentissage supervisé cible. |
| `extensions/pronostic.py`, `extensions/xjtu_complet.py` | Préparent les fenêtres biaxiales et évaluent les approches de régression selon les budgets d’annotations. |
| `extensions/analyse.py`, `extensions/figures.py` | Recalculent les tableaux et construisent les figures à partir des prédictions individuelles. |
| `verifier_projet.py`, `extensions/verification.py`, `extensions/controle_reprise.py` | Vérifient la couverture des cohortes, les métriques et la concordance des checkpoints. |

Les résultats de classification s’alignent sur les identifiants de fenêtre et, pour MFPT, sur les lignes du jeu préparé. En RUL, le roulement et l’âge de l’acquisition identifient l’observation. Les comparaisons associent ces clés aux méthodes, graines et budgets. Les partitions sont définies avant l’apprentissage.

[Retour au README](../README.md) · [Protocole expérimental](protocole_experimental.md)
