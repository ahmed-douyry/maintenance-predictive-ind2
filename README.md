# Maintenance prédictive à étiquettes rares — IND-2

Git conserve les pointeurs des trois dossiers d’entrée : `csv/`, `donnees_transfert/` et `donnees_xjtu_completes/`. DVC restaure leur contenu depuis le bucket privé Backblaze B2. Le propriétaire doit effectuer le premier `dvc push -r b2` avant de distribuer cette version.

**Installation par collaborateur, une fois par clone.** Installer DVC avec `uv tool install 'dvc[s3]'` et configurer localement une clé B2 individuelle autorisée à lire et lister le bucket (identifiants S3 via profil AWS ou variables d’environnement). Depuis la racine du dépôt :

```bash
git config --local core.hooksPath .githooks
dvc pull -r b2
```

Si votre clone utilise déjà des hooks personnalisés, intégrer les deux hooks fournis dans la configuration existante. Après une fusion, une avance rapide ou un rebase, Git déclenche la restauration DVC. Un `git pull` déjà à jour ne déclenche aucun hook : pour restaurer des fichiers absents dans ce cas, lancer `dvc pull -r b2`. En cas d’échec réseau, Git peut déjà avoir avancé ; relancer DVC après rétablissement de l’accès.

Pour publier de nouvelles données, lancer `dvc add` sur le dossier modifié, puis `dvc push -r b2` avant de committer et pousser son pointeur Git. Le ZIP GitHub contient les pointeurs ; restaurer les données avant d’utiliser le notebook.

**Ahmed Douyry · Imane Mekkaoui · Yazid Essoktani**
Master SDIA · ENSET Mohammedia · Intelligence artificielle avancée · 2026-2027

Ce **notebook Jupyter autonome** étudie le diagnostic vibratoire avec peu d’étiquettes sous changement de charge ou de banc. Il compare aussi les prédictions de durée de vie restante sur XJTU-SY et PRONOSTIA.

**[Résultats, preuves et statut des exigences](docs/resultats_et_exigences.md)** · [Protocole](docs/protocole_experimental.md) · [Scores RUL](analyse_scientifique/rul_scores.csv) · [Écart inter-machine](analyse_scientifique/ecart_inter_machine.csv)

**Ouvrir : [Maintenance_predictive_IND2_complet.ipynb](Maintenance_predictive_IND2_complet.ipynb).** Toutes les explications, les fonctions et les étapes d’apprentissage sont dans ses cellules. Aucun script Python extérieur n’est nécessaire.

Pour recalculer les nouveaux entraînements depuis le notebook, activer `REENTRAINER_TRANSFERT = True`. Les scripts équivalents sont dans `extensions/`. Les versions déjà épinglées couvrent toutes les nouvelles expériences.

## Reprise sur acquisitions et roulements indépendants

Le diagnostic complémentaire affecte les fichiers entiers à l’apprentissage (0 HP), à la validation (1 HP) et aux deux tests (2 et 3 HP). Les cinq méthodes sont comparées sur cinq graines. Le pronostic complémentaire utilise les signaux bruts des quinze roulements XJTU-SY, avec neuf roulements au train, trois réservés à la validation et trois au test dans chaque pli. Le contrôle MFPT ajoute un CNN appris depuis zéro avec uniquement les annotations cibles.

| Comparaison | Données et sorties |
|---|---|
| Diagnostic à acquisitions disjointes | [Budgets](resultats_cwru_acquisitions/label_budgets.csv) · [Résultats par graine](resultats_cwru_acquisitions/scores.csv) · [Courbes](resultats_cwru_acquisitions/performance.png) |
| Pronostic sur trois régimes | [Acquisitions et empreintes](donnees_xjtu_completes/acquisitions.csv) · [Scores](resultats_xjtu_complets/scores.csv) · [Par roulement](resultats_xjtu_complets/scores_par_roulement.csv) · [Trajectoires](resultats_xjtu_complets/trajectoires.png) |
| Coût en trajectoires XJTU-SY | [Budgets en roulements entiers](resultats_xjtu_trajectoires/budgets.csv) · [Scores par graine](resultats_xjtu_trajectoires/scores.csv) · [RMSE et log NASA](resultats_xjtu_trajectoires/performance.png) |
| Contrôle cible MFPT | [Scores avec CNN appris sur MFPT seul](resultats_transfert_reprise/comparaison/scores.csv) · [Concordance des réexécutions](resultats_transfert_reprise/comparaison_environnements.csv) |

Le contrôle par trajectoires a été entraîné sur Mac avec Python 3.10.22. Les expériences de reprise antérieures utilisent Python 3.10.14 et les versions indiquées dans `requirements.reprise.txt`. Le verrou historique reste associé aux checkpoints historiques. Pour reproduire les ajouts en CPU dans de nouveaux dossiers depuis la racine du dépôt :

```bash
python -m pip install -r requirements.reprise.txt
python -m extensions.acquisitions reproductions/cwru_groupes
python -m extensions.xjtu_complet entrainer donnees_xjtu_completes reproductions/xjtu_15_brut
python -m extensions.mfpt_cible reproductions/mfpt_cible
python -m extensions.xjtu_complet trajectoires donnees_xjtu_completes reproductions/xjtu_par_roulement
```

Pour reconstruire les fenêtres à partir des originaux, télécharger les six volumes RAR, vérifier leurs empreintes depuis le répertoire des volumes avec `sha256sum -c /chemin/du/depot/verification/xjtu_volumes.sha256`, puis extraire le premier volume avec `unrar x XJTU-SY_Bearing_Datasets.part01.rar`. Depuis le dépôt, exécuter `python -m extensions.xjtu_complet preparer /chemin/XJTU-SY_Bearing_Datasets reproductions/fenetres_xjtu`. [Distribution des auteurs](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets) · [Volumes bruts](https://drive.google.com/drive/folders/1ueg67JZcIoAM6KiOz1a4XDkh6lh2Y8Ii)

## Contenu

| Élément | Rôle |
| --- | --- |
| `Maintenance_predictive_IND2_complet.ipynb` | Notebook exécuté couvrant données, modèles, apprentissage, graphiques, erreurs et prédiction |
| `csv/signaux_fenetres.csv` | 4 521 fenêtres réelles de 1 024 points, identifiées par `window_id` |
| `csv/metadonnees_fenetres.csv` | Classes, charges, acquisitions d’origine et partitions |
| `csv/caracteristiques_spectrales.csv` | 40 caractéristiques par fenêtre |
| `csv/fichiers_origine.csv` | URL officielles, fréquences et SHA-256 des 40 fichiers CWRU sélectionnés |
| `csv/dictionnaire_colonnes.csv` | Signification des colonnes et unités |
| `sorties_experience/` | Scores, prédictions, figures, historiques et checkpoints de l’exécution validée |
| `bibliographie.csv` et `references.bib` | 23 références, niveau de consultation et export BibTeX |
| `docs/protocole_experimental.md` | Protocole scientifique, réglages et limites |
| `requirements.txt` | Versions des bibliothèques principales |
| `requirements.lock.txt` | Environnement complet installé et vérifié pour cette livraison |
| `verification_notebook.json` | Vérification de l’exécution autonome |
| `executer_notebook.py` | Commande unique de relecture ou de réentraînement, dans un dossier isolé |
| `verifier_projet.py` | Audit des données, modèles, métriques, annotations et livrables |
| `tests/` | Tests du code effectivement contenu dans le notebook |
| `presentation/` | PowerPoint modifiable, PDF, notes, sources des images et lien Canva |
| `verification/` | Preuves de l’audit final et de la reproduction |

## Démarrer

Environnement de référence : **Python 3.12, Linux, PyTorch CPU**.

```bash
python3 -m venv .venv
# Linux (référence historique, Python 3.12)
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
```

Sur Mac arm64, créer l’environnement de reprise avec Python 3.10. Les versions installées sur la machine de validation figurent dans le rapport.

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python -r requirements.reprise.txt
source .venv/bin/activate
```

## Vérifier ou reproduire depuis un terminal

Depuis le dossier cloné, avec l’environnement activé :

```bash
# Tests des fonctions contenues dans le notebook
python -m unittest discover -s tests -v

# Audit des données, des métriques et des livrables enregistrés
python verifier_projet.py

# Vérifier aussi les prédictions en rechargeant les 60 checkpoints
python verifier_projet.py --modeles

# Relire CWRU et les transferts ; la section GB historique XJTU-SY recalcule ses modèles
python executer_notebook.py

# Reproduction complète de CWRU et des expériences externes
python executer_notebook.py --reentrainer --sortie reproductions/experience_complete
```

Le dossier de sortie doit être nouveau ou vide. Les résultats livrés ne sont jamais écrasés. La relance complète utilise le Python courant, les CSV du dépôt, le CPU et les graines fixées ; elle ne change ni les hyperparamètres ni les partitions après consultation des tests. Elle vérifie une reproduction, pas une validation indépendante. Les téléchargements MATLAB restent facultatifs. Le temps dépend du processeur. Le fichier `execution.json` distingue la réussite de l’exécution et la concordance des scores/prédictions avec la référence.

## Ouvrir le notebook

Ouvrir le notebook avec VS Code ou Jupyter, sélectionner cet environnement Python, puis **Exécuter tout**. Conserver tous les dossiers du dépôt à côté du notebook, notamment les données compactes et checkpoints. Les sorties enregistrées sont consultables immédiatement sur GitHub, sans installation.

La cellule de configuration propose deux usages :

- `REENTRAINER = True` : réentraîner tous les modèles depuis les CSV. Une nouvelle exécution est conservée dans un dossier distinct si les résultats existants sont déjà présents. L’exécution vérifiée a pris environ 12 minutes sur la machine utilisée ; le temps dépend du processeur.
- `REENTRAINER = False` (**défaut**) : relire les résultats et les modèles fournis, après vérification de la configuration et des données, sans relancer les apprentissages.

`REGENERER_CSV_DEPUIS_MAT = True` permet de reconstruire les CSV depuis les acquisitions MATLAB officielles. Cette étape facultative nécessite Internet. Avec les CSV fournis et les bibliothèques installées, le calcul fonctionne hors ligne.

Les CSV `reference_*` correspondent à l’exécution antérieure et servent uniquement au contrôle de reproduction. Ils ne sont pas utilisés pour régler les modèles.

## Option Google Colab

Le dépôt est privé. Télécharger son ZIP depuis une session GitHub autorisée, l’extraire et placer le dossier du projet dans Google Drive, ou utiliser un dossier Colab déjà extrait. Aucun jeton GitHub n’est à inscrire dans le notebook.

Le montage de Drive est **facultatif**. Pour l’activer dans Colab, définir `UTILISER_GOOGLE_DRIVE = True` et renseigner `DOSSIER_PROJET_DRIVE` avec le chemin exact du dossier contenant `csv/signaux_fenetres.csv`. En local, garder `False`. La recherche aléatoire du premier dossier CSV de tout le Drive a été supprimée.

Les tests sur Mac, les prédictions réévaluées et les écarts numériques figurent dans le [rapport de validation](docs/resultats_et_exigences.md#validation-sur-mac).

Le calcul de référence a été vérifié sous Linux, Python 3.12 et les versions de `requirements.txt`. L’authentification Drive et le runtime Colab ne sont pas annoncés comme testés ; des versions différentes peuvent modifier les résultats ou les durées.

## Expérience

Quatre classes : sain, bague intérieure, bille et bague extérieure. Charges moteur 0–1 HP pour l’apprentissage source ; charges 2 et 3 HP pour les tests cibles. Découpage temporel avant fenêtrage, fenêtres sans recouvrement et bandes de garde de 2 048 points.

Fractions d’étiquettes : **1 %, 5 %, 20 %, 100 %**. Graines : **17, 42, 2026**. Les étiquettes de validation sont comptées, et les arrondis par classe sont consignés. Les mêmes sous-ensembles sont utilisés pour toutes les méthodes.

Les cinq comparaisons sont :

1. Caractéristiques temporelles, spectrales et d’enveloppe + gradient boosting.
2. CNN 1D supervisé entraîné de zéro.
3. Même CNN pré-entraîné sans étiquettes puis ajusté : méthode principale.
4. Encodeur pré-entraîné figé, seule la tête linéaire est apprise.
5. Pré-entraînement sans augmentations : ablation du composant d’augmentation.

Les **60 modèles aval et six pré-entraînements ont réellement été exécutés depuis les CSV**, dans un dossier isolé du projet initial. Les modèles ont été figés avant l’évaluation finale. Les 180 mesures et 164 880 prédictions ont été contrôlées, et les F1 recalculés. Les scores reproduisent exactement l’exécution initiale à partir des fichiers MATLAB.

## Résultat illustratif

À 5 % d’étiquettes sur la charge cible 3 : F1 macro en %, moyenne ± écart-type entre trois graines.

| Méthode | F1 macro |
| --- | --- |
| CNN supervisé de zéro | 89,56 ± 0,52 |
| SSL + ajustement | 91,91 ± 3,43 |
| Spectre + gradient boosting | 92,77 ± 8,24 |

La différence appariée SSL − CNN vaut **+2,35 ± 2,91 points**. Le gain dépend du budget et du domaine ; cette mesure ne démontre pas une supériorité générale. Tous les résultats, y compris les ablations et les erreurs, restent visibles dans le notebook.

## Données et périmètre

Source : [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file). Les fichiers officiels sont au format MATLAB ; les CSV de ce dépôt sont les exports préparés pour cette expérience. Le notebook explique aussi les alternatives PRONOSTIA/FEMTO, XJTU-SY et MFPT. Les données restent attribuées à leur source ; ce dépôt ne leur attribue aucune licence nouvelle.

L’expérience CWRU historique porte sur le **diagnostic sous changement de charge d’un même banc**, avec possibles roulements communs entre charges. Elle ne démontre pas un transfert entre machines indépendantes. Les fenêtres restent corrélées au sein d’une acquisition, et leur nombre ne correspond pas au nombre de roulements indépendants.

## Pronostic XJTU-SY

La section sur les indicateurs XJTU-SY s’exécute indépendamment du diagnostic CWRU. Le [CSV de vibrations](csv/xjtu_sy_vibrations.csv) réunit huit indicateurs par acquisition pour les 15 roulements XJTU-SY. Les données dérivées proviennent de [cette version du jeu de caractéristiques](https://github.com/stellumina/xjtu-sy-rul-benchmark/tree/b87d0be257fb78e8c0bd88f73a0ca0cb348263a9/data/features). Cinq plis réservent successivement chaque roulement au test. Les [scores](sorties_rul/scores.csv) donnent la RMSE en minutes et la somme des pénalités NASA par méthode, budget et graine. Le pilote brut suivant mesure le transfert vers PRONOSTIA, avec les signaux, modèles et résultats dans `donnees_transfert/`, `resultats_rul_brut/` et `analyse_scientifique/`.

## Présentation et portée de la remise

La [présentation finale](presentation/README.md) contient 15 diapositives en 16:9, le PowerPoint modifiable, le PDF et les notes pour 12 minutes. Les sources des images distinguent les photos réelles, les illustrations et les activations calculées.

Le notebook et la présentation couvrent également le contrôle par acquisition et le pronostic brut sur les trois régimes. L’article Word/PDF est exclu de cette mise à jour à la demande des auteurs ; il reste nécessaire pour la remise complète du module. Les transferts exécutés couvrent CWRU vers MFPT et XJTU-SY vers PRONOSTIA. La répartition réelle des contributions doit être renseignée par les membres du groupe.

Les 23 titres de la bibliographie ont été comparés aux métadonnées des éditeurs, de Crossref, de HAL ou d’arXiv. [Vérification référence par référence](verification/bibliographie_mac.json) Les niveaux de consultation sont conservés dans le CSV : aucune lecture intégrale supplémentaire ne doit être déduite d’un contrôle technique des liens.

Assistance IA utilisée pour la préparation du code, la structuration du notebook, l’aide à l’analyse, la présentation et les vérifications techniques ; les auteurs restent responsables de vérifier et comprendre le contenu. Les références les plus proches doivent être lues intégralement avant l’article.

Les chemins affichés dans les sorties du notebook ont été rendus relatifs lors de la préparation du dépôt ; les calculs, scores et poids sont inchangés.

[Reprendre le projet dans un autre compte après un git pull](docs/reprise.md)

## Réplication Colab par roulement

Les [60 scores](resultats_colab_roulements/scores.csv) ont été recalculés à partir de 552,960 prédictions. Le dossier comprend 255 fichiers de modèles. La comparaison avec la référence Mac utilise une tolérance absolue de 0,0001 minute. Écart maximal observé : 0.019516 minutes. [Détail par méthode](verification/replication_colab_roulements.json).
