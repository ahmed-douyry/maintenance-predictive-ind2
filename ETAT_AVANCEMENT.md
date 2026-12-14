# Reprendre IND-2 sur une autre machine

**Point de sauvegarde du 14 décembre 2026 à 13 h 54 UTC.** Commit de départ `c9ca65c`, avec des modifications locales et des résultats encore non suivis par Git. La priorité est de récupérer le dossier de travail complet.

## Emporter le travail

Copier le dossier du projet **avec** `resultats_xjtu_trajectoires/`, `verification/`, les fichiers modifiés et `reproductions/replication_mac/`. Ce dernier dossier est ignoré par Git. Un clone du commit de départ seul perdrait le travail local. Recréer l’environnement Python sur la machine d’arrivée.

Pour obtenir une archive locale depuis la racine du projet, choisir un nom de sortie neuf. La commande ci-dessous conserve les données compactes, les checkpoints, l’historique Git et les reproductions. Les quatre exclusions correspondent à l’environnement local, aux caches et aux archives brutes facultatives.

```sh
tar --exclude='./.venv' --exclude='__pycache__' --exclude='.DS_Store' --exclude='./donnees_brutes' -czf "../IND2-reprise-$(date +%Y%m%d-%H%M%S).tar.gz" .
```

Une copie faite pendant l’entraînement peut contenir un bloc partiel. Si le Mac termine ensuite, recopier le dossier de réplication et les derniers rapports avant la bascule.

## Ce qui est déjà acquis

| Travail | Preuve locale |
|---|---|
| Expériences historiques CWRU, contrôle par acquisitions disjointes à cinq graines, transferts CWRU → MFPT et XJTU-SY → PRONOSTIA, RUL brute sur les trois régimes XJTU-SY | [Synthèse et tableau des exigences](docs/resultats_et_exigences.md) |
| Nouvelle expérience entraînée sur Mac, avec 1, 3, 6 ou 9 roulements entiers annotés. Cinq méthodes, trois graines, cinq plis. Les 240 checkpoints aval et les prédictions de la médiane ont permis de vérifier 552 960 prédictions | [Scores](resultats_xjtu_trajectoires/scores.csv) · [Budgets](resultats_xjtu_trajectoires/budgets.csv) · [Audit](verification/audit_mac.json) |
| 19 tests réussis. Notebook relu intégralement, 49 cellules de code et 14 figures. Présentation mise à jour, 15 diapositives | [Tests](verification/tests_mac.txt) · [Relecture](verification/relecture_mac.json) · [Présentation](presentation/README.md) |

À trois roulements annotés, la RMSE moyenne vaut 934,79 min pour le SSL gelé et 965,30 min pour le CNN de zéro. Ce résultat dépend du budget et du régime. Les écarts numériques observés pendant la relecture des anciens poids sur Mac sont consignés dans l’audit. Le calcul de NASA conserve les erreurs en minutes et les constantes 13 et 10.

## Où en était la réplication indépendante

Le dossier de la relance est `reproductions/replication_mac/`. À l’instant de la sauvegarde, les 66 checkpoints CWRU historiques avaient été écrits, ainsi que le marqueur `sorties_experience/COMPLETE.json`. Les prédictions MFPT, celles du pilote RUL et le contrôle MFPT cible seule étaient présents dans `transfert_reproduction_fid5k_k7/`. La cellule 92 sur 94 travaillait sur le contrôle CWRU par acquisitions disjointes. Le rapport final `execution.json` était encore absent.

**Premier geste sur la prochaine machine** : vérifier si `reproductions/replication_mac/execution.json` est arrivé depuis ce point de sauvegarde. S’il existe, lire son statut et ses comparaisons avant toute relance. Distinguer la fin de l’exécution de la concordance des prédictions.

1. Depuis la racine, créer un environnement Python 3.10. Sur le Mac de reprise, Python était en version 3.10.22. Installer les dépendances avec `python -m pip install -r requirements.reprise.txt`, puis lancer `python -m unittest discover -s tests -v`.
2. Si la réplication est partielle, conserver le dossier copié. Pour une réplication intégrale, utiliser `python executer_notebook.py --reentrainer --sortie reproductions/replication_autre_machine` avec un **dossier neuf**. Ce lanceur recommence depuis le début. Pour poursuivre uniquement les blocs manquants, le README fournit les commandes séparées pour CWRU par acquisitions, XJTU-SY par acquisitions et XJTU-SY par roulements. Enregistrer chaque bloc dans un dossier neuf et préciser la machine qui l’a produit.
3. Comparer les sorties par identifiant, graine, méthode, budget et domaine. Consigner les écarts entre environnements, notamment pour le Gradient Boosting. Garder les anciens résultats comme référence.
4. Finaliser le manifeste de livraison après vérification des modifications attendues. Lors du pointage, **neuf empreintes** du manifeste racine différaient du contenu local. Conserver le manifeste historique. Exécuter ensuite `python verifier_projet.py --modeles --rapport verification/audit_autre_machine.json`. Le statut `executed_with_differences` signale un écart mesuré et doit être expliqué dans la synthèse.
5. Mettre à jour le tableau des exigences et les preuves avec l’issue effective de la réplication. Le modèle temporel RUL et le transfert de tâche CWRU vers RUL sont des extensions facultatives non réalisées. L’article scientifique reste hors du périmètre autorisé.

**Message à donner au prochain assistant** : « Lis ETAT_AVANCEMENT.md, vérifie les fichiers réellement copiés et les rapports plus récents que ce point de sauvegarde. Termine la réplication et les contrôles encore ouverts en préservant toutes les références et l’article. »

## Reprise Linux après le pull de 4ef40b2

Python 3.10.22, dépendances CPU de reprise. Les trois blocs restants ont été réentraînés dans des dossiers neufs. Le rapport final du Mac reste absent de cette copie. Comparaison par identifiant sur les mêmes observations et cibles.

| Bloc | Prédictions | Hors tolérance | Écart maximal |
|---|---:|---:|---:|
| cwru_groupes | 234000 | 0 | 0 |
| xjtu_acquisitions | 552960 | 0 | 0 |
| xjtu_roulements | 552960 | 79763 | 0.018528 |

Les classes sont comparées exactement, les RUL avec une tolérance absolue de 0,0001 minute. Le détail par méthode figure dans le rapport de réplication. [Comparaisons](verification/replication_linux_blocs.json) · [Audit des checkpoints](verification/audit_autre_machine.json).

## Réplication Colab par roulement

Les [60 scores](resultats_colab_roulements/scores.csv) ont été recalculés à partir de 552,960 prédictions. Le dossier comprend 255 fichiers de modèles. La comparaison avec la référence Mac utilise une tolérance absolue de 0,0001 minute. Écart maximal observé : 0.019516 minutes. [Détail par méthode](verification/replication_colab_roulements.json).
