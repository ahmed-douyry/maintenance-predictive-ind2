# Vérification finale de la livraison IND-2

Cette vérification porte sur le **code, les données, les résultats et la présentation**. L’article scientifique Word/PDF est hors du périmètre demandé pour cette mise à jour.

## Contrôles sur Mac arm64

Le notebook livré contient 49 cellules de code exécutées. Les nouveaux tests recalculent également les scores à partir des 552 960 prédictions de l’expérience par trajectoires. Le rapport de relecture des poids conserve les tolérances de référence, compte tous les dépassements et rend un code de sortie 1 en cas de divergence numérique. [Relecture du notebook](relecture_mac.json) · [19 tests](tests_mac.txt) · [Audit des checkpoints](audit_mac.json)

La version antérieure du manifeste de livraison reste disponible pour identifier la livraison historique. Le manifeste à la racine décrit les fichiers de la livraison actualisée. [Manifeste historique](manifeste_historique.json)

## Vérification des extensions

Les rapports datés de novembre concernent le volet historique CWRU. Les contrôles de décembre couvrent les 45 cellules du notebook étendu, les trois jeux externes, les partitions, les scores RUL et le rechargement des checkpoints de régression. Les tests incluent les RUL officielles des trajectoires tronquées, le signe du score NASA et sa stabilité numérique.

## Preuves conservées

| Fichier | Ce qu’il établit |
| --- | --- |
| `audit_final.json` | Intégrité des CSV, séparation des partitions, budgets, métriques, erreurs, checkpoints et livrables |
| `reproduction_complete.json` | Réentraînement réel des 60 modèles aval et six encodeurs dans un dossier isolé, puis comparaison avec les résultats fournis |
| `relecture_environnement_neuf.json` | Installation séparée, exécution des 35 cellules et conservation des six figures dans le notebook livré |
| `installation_neuve.json` | Versions de l’environnement installé depuis le fichier de dépendances et résultat de `pip check` |
| `tests_notebook.txt` | Sept tests portant sur les définitions réellement contenues dans le notebook |
| `bibliographie_liens.json` | Contrôle technique des 20 références, avec distinction entre page accessible et DOI confirmé par métadonnées |

Les résultats expérimentaux de référence restent dans `sorties_experience/`. Les contrôles ne les ont pas remplacés par des résultats sélectionnés après consultation des tests. Le notebook conserve tous les résultats positifs et négatifs. Une reproduction sur les mêmes données vérifie le calcul ; elle ne crée pas une validation indépendante.

La présentation contient les trois auteurs confirmés, les 15 diapositives, les notes orales, les sources des images, la distinction entre photographies et illustrations, et les limites du protocole. Les fichiers PowerPoint/PDF sont dans `presentation/`.

## Relancer les contrôles

```bash
python -m unittest discover -s tests -v
python verifier_projet.py
python verifier_projet.py --modeles
python executer_notebook.py
python executer_notebook.py --reentrainer --sortie reproductions/nouvelle_execution
```

Les fichiers MATLAB ne sont pas nécessaires à la relecture ou à l’apprentissage depuis les CSV. S’ils sont déjà disponibles, `python verifier_projet.py --mat-dir /chemin/vers/les_mat` contrôle en plus les empreintes des 40 acquisitions et reconstruit exactement les fenêtres.

## Portée de la remise complète du module

Le contrôle technique ne remplace pas les éléments suivants :

- l’article scientifique Word/PDF, volontairement exclu de cette livraison ;
- la discussion du périmètre de généralisation à partir des deux paires de bancs évaluées ;
- la lecture intégrale des travaux les plus proches, non attestée par un simple contrôle des liens ;
- la déclaration par les membres de leurs contributions réelles et la préparation individuelle à la soutenance ;
- l’accès de l’enseignant au dépôt privé et, si nécessaire, au document Canva.

L’authentification Google Drive dans Colab, une exécution sous Windows et l’export natif Canva ne sont pas annoncés comme vérifiés. L’environnement de référence et les fichiers livrés sont documentés précisément.

### Rapports de décembre

- [Exécution des 45 cellules](relecture_extensions.json)
- [Tests de partition et de métriques](tests_extensions.txt)
- [Vérification des sources supplémentaires](sources_extensions.json)
- [Reproduction des prédictions après réentraînement des extensions](reproduction_transferts.json)

Le mode lecture réajuste les deux baselines historiques XJTU-SY. Le réentraînement des modèles CWRU et des transferts dispose de paramètres distincts dans le notebook.
