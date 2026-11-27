# Vérification finale de la livraison IND-2

Cette vérification porte sur le **code, les données, les résultats et la présentation**. L’article scientifique Word/PDF est hors du périmètre demandé pour cette mise à jour.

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
- la décision de l’enseignant sur le périmètre scientifique : le catalogue mentionne un transfert inter-machine, tandis que l’expérience actuelle porte sur un changement de charge d’un même banc ;
- la lecture intégrale des travaux les plus proches, non attestée par un simple contrôle des liens ;
- la déclaration par les membres de leurs contributions réelles et la préparation individuelle à la soutenance ;
- l’accès de l’enseignant au dépôt privé et, si nécessaire, au document Canva.

L’authentification Google Drive dans Colab, une exécution sous Windows et l’export natif Canva ne sont pas annoncés comme vérifiés. L’environnement de référence et les fichiers livrés sont documentés précisément.
