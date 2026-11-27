# Protocole expérimental figé — CWRU IND-2 v1

Ce protocole correspond à `configs/main.json`, rédigé avant l’évaluation réelle. Les métriques de test ne pilotent aucun choix de modèle. Toute nouvelle hypothèse après lecture des résultats requiert un nouveau protocole et une nouvelle validation indépendante ; un simple changement de dossier ne recrée pas un test vierge.

## Hypothèses et critères

H1 : le pré-entraînement augmente le F1 macro aux budgets 1 % et 5 % par rapport au CNN de zéro. H2 : cet avantage subsiste sur les charges 2 et 3 HP, jamais accessibles au pré-entraînement. H3 : les augmentations du pré-entraînement contribuent à l’effet observé.

Critère principal : différence appariée de F1 macro entre `ssl_finetune` et `cnn_scratch` à chaque budget et domaine. On rapporte les trois différences individuelles, leur moyenne et leur écart-type ; on ne déclare pas de significativité à partir de trois graines. Une différence moyenne inférieure à sa variabilité est qualifiée de fragile.

Critère d’économie d’annotation préfixé : plus petit budget testé atteignant **F1 macro moyen ≥ 0,90**, par domaine et méthode. Pas d’interpolation entre budgets et pas d’affirmation d’un facteur d’économie si le seuil n’est pas atteint. L’observation de ce seuil sur test est descriptive, sans sélection d’un modèle à déployer.

## Données et tâche

Source : [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file), canal DE. Fichiers de défauts de la table [12k DE](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data) et quatre [baselines normales](https://engineering.case.edu/bearingdatacenter/normal-baseline-data).

Quatre classes : sain, bague intérieure, bille et bague extérieure. Défauts de 0,007 / 0,014 / 0,021 pouce ; bague extérieure à 6 h seulement. Quatre charges de 0 à 3 HP ; dix enregistrements par charge, quarante au total. Les trois tailles de défaut sont regroupées par type et restent accessibles à l’analyse des erreurs.

Le signal sain à 48 kHz est converti à 12 kHz par filtre polyphasé anti-repliement (`resample_poly`, facteur 1/4). Les défauts DE sont déjà à 12 kHz. Cette distinction est documentée dans l’étude de Smith et Randall, DOI [10.1016/j.ymssp.2015.04.021](https://doi.org/10.1016/j.ymssp.2015.04.021) ; la page des seules baselines ne précise pas elle-même la fréquence. On conserve les premiers 120 000 points au maximum **après** rééchantillonnage. Le premier enregistrement sain est plus court et n’est pas artificiellement prolongé.

`99.mat` contient plusieurs clés DE : sélectionner exactement `X099_DE_time`, jamais la première variable contenant `DE`. Les fichiers 236 et 237 ont des anomalies de saturation signalées dans la littérature : ils restent dans le test prédéclaré, sans exclusion postérieure selon la performance. Les artefacts d’acquisition et la différence de procédure entre sain et défaut restent des limites.

Vérification complémentaire de la source : la [version déposée par l’auteur](https://www.researchgate.net/publication/276248554_Rolling_Element_Bearing_Diagnostics_Using_the_Case_Western_Reserve_University_Data_A_Benchmark_Study), section 3.2 et tableau A1, confirme les baselines à 48 kHz. Son tableau 3 signale les portions écrêtées de 236DE et 237DE. « Charge » désigne ici la charge du moteur ; elle ne doit pas être assimilée à une variation indépendante de la charge radiale du roulement.

## Séparation et absence d’accès au domaine cible

- Source : charges 0 et 1. Par enregistrement, premières 60 % des valeurs pour le train ; zone suivante jusqu’à 80 % pour la validation ; fin pour le test source.
- Une bande de garde de 2 048 points sépare train/validation et validation/test. Découpage **avant** fenêtrage ; fenêtres de 1 024 points, pas de recouvrement, dernières fenêtres incomplètes abandonnées.
- Cible : charges 2 et 3, évaluées séparément. Ni les signaux ni les étiquettes cibles ne participent aux optimisations, à la normalisation apprise ou à l’arrêt anticipé.
- Le CNN centre et normalise chaque fenêtre isolément ; aucun ajustement global sur le test. Le gradient boosting conserve l’amplitude brute dans ses caractéristiques temporelles.
- Le pré-entraînement utilise toutes les fenêtres de **train source** sans leurs étiquettes ; jamais celles de validation ou de test.

L’audit automatique contrôle unicité des identifiants, non-recouvrement, bandes de garde, classes présentes et charges disjointes. Il ne démontre pas l’indépendance des roulements : CWRU peut réutiliser les mêmes composants sous plusieurs charges.

## Budget d’étiquettes

Fractions : 1 %, 5 %, 20 %, 100 %. Tirage stratifié par classe, permutation fixe par graine, sous-ensembles strictement imbriqués. Effectif par classe = `max(1, ceil(fraction × effectif_disponible))`. Les fenêtres ne sont pas des unités d’annotation indépendantes ; plusieurs fenêtres du même fichier peuvent partager une seule annotation d’acquisition.

La validation est raréfiée selon la même règle, avec une permutation différente (`graine + 10000`). Ses étiquettes sont comptées dans le budget total. Les méthodes utilisent exactement les mêmes fenêtres étiquetées et le même jeu de validation pour une graine et un budget. Les fichiers `label_budgets.csv` et `label_selections.json` permettent de vérifier effectifs et identifiants.

## Méthodes et réglages

1. **Spectre + gradient boosting** : 8 statistiques temporelles, 16 caractéristiques FFT et 16 caractéristiques du spectre d’enveloppe. RMS, écart-type, crête, amplitude crête-à-crête, moyenne absolue, facteur de crête, asymétrie et kurtosis ; centroïde, dispersion, entropie, fréquence dominante et 12 bandes de 500 Hz pour chaque spectre. Grille fixée : profondeurs {1,2}, taux {0,03; 0,1}, 100 arbres. Sélection par log-loss sur validation source raréfiée. Pondération inverse des effectifs de classes.
2. **CNN supervisé** : trois convolutions 1D, canaux 16/32/64, noyaux 31/15/7, strides 4/4/2, GroupNorm, GELU, moyenne temporelle globale et tête linéaire à quatre classes.
3. **SSL + ajustement** : même CNN ; pré-entraînement contrastif puis apprentissage de tous les paramètres sur les étiquettes disponibles.
4. **SSL + tête linéaire** : encodeur du cas 3 figé, seule la tête est entraînée.
5. **SSL sans augmentations de pré-entraînement** : perte identique, deux vues identiques de chaque fenêtre ; les autres fenêtres restent des négatifs. Les augmentations aval sont conservées pour isoler le composant retiré.

Augmentations temporelles : gain uniforme [0,8; 1,2], bruit gaussien d’écart-type 0,03, décalage circulaire individuel et masquage contigu de 5 % des points. L’invariance supposée à ces perturbations est une hypothèse, pas une propriété établie de tous les défauts.

Projection SSL : MLP 64→64→32, GELU ; perte NT-Xent, température 0,2 ; 35 époques fixes, batch 64, `drop_last=True`. Optimiseur AdamW, taux 0,001, décroissance 0,0001. Pas d’arrêt piloté par des étiquettes pendant le SSL.

Aval : AdamW, taux 0,001, décroissance 0,0001, maximum 60 époques, patience 12 sur log-loss de validation, seuil d’amélioration 10⁻⁶. Cross-entropy pondérée par classe au train. Même architecture, augmentations et règle d’arrêt pour CNN de zéro et ajustement SSL. Pas d’augmentation aval pour la tête linéaire figée.

Les hyperparamètres neuronaux sont fixés sans recherche par le test ; la baseline dispose d’une petite grille de validation explicite. Le surcoût de calcul SSL est mesuré et ne constitue pas une comparaison à budget de calcul égal. La baseline conserve l’amplitude brute alors que le CNN normalise chaque fenêtre ; cette différence de représentation doit être discutée, sans lui attribuer causalement un écart en l’absence d’une ablation dédiée. Le contraste entre fenêtres d’une même classe peut produire de faux négatifs : c’est une limite de l’objectif contrastif retenu.

## Exécution, gel et statistiques

CPU, deux threads PyTorch ; graines 17, 42, 2026. 3 graines × 4 budgets × 5 méthodes = **60 modèles aval**, plus six pré-entraînements. Les poids SSL sont réutilisés entre budgets sans jamais changer les sous-ensembles supervisés.

Tous les modèles sont entraînés et figés avant `MODELS_FROZEN.json` ; une phase finale produit les prédictions test source, charge 2 et charge 3. Chaque modèle réalise une seule prédiction finale par partition. Ne pas modifier les hyperparamètres après lecture de ces résultats.

F1 macro principal, F1 par classe, accuracy et log-loss secondaires. Moyenne et écart-type échantillonnal (`ddof=1`) sur les graines ; conserver les valeurs individuelles. Écart de transfert = F1(source) − F1(cible). Les intervalles fondés sur l’indépendance de milliers de fenêtres d’un même fichier seraient trompeurs : aucun n’est rapporté.

Durées d’ajustement, pré-entraînement, latence de la prédiction et paramètres entraînables sont enregistrés. La latence indiquée n’inclut pas extraction spectrale, chargement disque et normalisation ; c’est une mesure locale du modèle, pas une latence industrielle complète.

## Analyse des erreurs prévue

Matrices de confusion normalisées par classe ; erreurs selon classe et taille de défaut ; erreurs avec confiance élevée. Les matrices agrégeant les graines répètent les mêmes fenêtres et sont seulement descriptives. Les fichiers de prédictions rendent possible une inspection sans réentraîner les modèles sur les cas d’erreur.

## Limites et extension

Le test source reste dans les mêmes acquisitions, et le changement de charge ne prouve ni le transfert inter-machine ni le transfert à de nouveaux roulements. Les défauts sont artificiellement provoqués sur banc ; la taille d’un défaut n’est pas une horloge de dégradation. Un vrai test inter-machine nécessite un autre banc, des groupes de roulements disjoints et une définition de classes compatible. Une étude RUL nécessite XJTU-SY ou PRONOSTIA, avec séparation par roulement complet et définition explicite de la cible RUL. Ces extensions ne sont pas annoncées comme réalisées.
