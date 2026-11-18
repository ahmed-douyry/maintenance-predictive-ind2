# Maintenance prédictive à étiquettes rares — IND-2

Un **notebook Jupyter autonome** pour étudier si le pré-entraînement auto-supervisé améliore le diagnostic vibratoire lorsque les étiquettes sont rares, et si ce gain subsiste sous changement de charge moteur.

**Ouvrir : [Maintenance_predictive_IND2_complet.ipynb](Maintenance_predictive_IND2_complet.ipynb).** Toutes les explications, les fonctions et les étapes d’apprentissage sont dans ses cellules. Aucun script Python extérieur n’est nécessaire.

## Contenu

| Élément | Rôle |
| --- | --- |
| `Maintenance_predictive_IND2_complet.ipynb` | 66 cellules, dont 33 cellules Python exécutées : données, modèles, apprentissage, graphiques, erreurs et prédiction |
| `csv/signaux_fenetres.csv` | 4 521 fenêtres réelles de 1 024 points, identifiées par `window_id` |
| `csv/metadonnees_fenetres.csv` | Classes, charges, acquisitions d’origine et partitions |
| `csv/caracteristiques_spectrales.csv` | 40 caractéristiques par fenêtre |
| `csv/fichiers_origine.csv` | URL officielles, fréquences et SHA-256 des 40 fichiers CWRU sélectionnés |
| `csv/dictionnaire_colonnes.csv` | Signification des colonnes et unités |
| `sorties_experience/` | Scores, prédictions, figures, historiques et checkpoints de l’exécution validée |
| `bibliographie.csv` | 20 références préparatoires et niveau de consultation |
| `requirements.txt` | Versions de l’environnement de référence |
| `verification_notebook.json` | Vérification de l’exécution autonome |

## Démarrer

Environnement de référence : **Python 3.12, Linux, PyTorch CPU**.

```bash
python3 -m venv .venv
# Linux / macOS
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Ouvrir le notebook avec VS Code ou Jupyter, sélectionner cet environnement Python, puis **Exécuter tout**. Conserver `csv/` à côté du notebook. Les sorties enregistrées sont consultables immédiatement sur GitHub, sans installation.

La cellule de configuration propose deux usages :

- `REENTRAINER = True` : réentraîner tous les modèles depuis les CSV. Une nouvelle exécution est conservée dans un dossier distinct si les résultats existants sont déjà présents. L’exécution vérifiée a pris environ 12 minutes sur la machine utilisée ; le temps dépend du processeur.
- `REENTRAINER = False` : relire les résultats et les modèles fournis, après vérification de la configuration et des données, sans relancer les apprentissages.

`REGENERER_CSV_DEPUIS_MAT = True` permet de reconstruire les CSV depuis les acquisitions MATLAB officielles. Cette étape facultative nécessite Internet. Avec les CSV fournis et les bibliothèques installées, le calcul fonctionne hors ligne.

Les CSV `reference_*` correspondent à l’exécution antérieure et servent uniquement au contrôle de reproduction. Ils ne sont pas utilisés pour régler les modèles.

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

Cette étude porte sur le **diagnostic sous changement de charge d’un même banc**, avec possibles roulements communs entre charges. Elle ne démontre pas un transfert entre machines indépendantes. Les fenêtres restent corrélées au sein d’une acquisition, et leur nombre ne correspond pas au nombre de roulements indépendants.

Les données sélectionnées ne constituent pas des trajectoires jusqu’à la panne : aucune durée de vie résiduelle ni score NASA n’est calculé. Une étude de pronostic nécessiterait un protocole distinct, par exemple sur PRONOSTIA ou XJTU-SY.

L’article scientifique reste à rédiger en dernier. Assistance IA utilisée pour la préparation du code, la structuration du notebook et l’aide à l’analyse ; les auteurs restent responsables de vérifier et comprendre le contenu. Les références les plus proches doivent être lues intégralement avant l’article.

Les chemins affichés dans les sorties du notebook ont été rendus relatifs lors de la préparation du dépôt ; les calculs, scores et poids sont inchangés.
