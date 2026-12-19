<div align="center">
  <!-- En-tête créatif -->
  <img alt="Maintenance prédictive — projet IND-2" src="https://capsule-render.vercel.app/api?type=waving&color=00B4D8&height=150&section=header&text=Maintenance%20pr%C3%A9dictive%20IND-2&fontSize=50&fontAlignY=35&fontColor=ffffff" width="100%"/>

  <!-- Animation texte ciblant "Ce que fait le projet" et "Pourquoi c'est utile" -->
  <img src="https://readme-typing-svg.herokuapp.com?font=JetBrains+Mono&weight=700&size=20&duration=3000&pause=1000&color=00B4D8&center=true&vCenter=true&width=600&lines=Diagnostic+vibratoire+%C3%A0+%C3%A9tiquettes+rares;Transfert+entre+bancs+de+roulements;Pr%C3%A9diction+de+la+dur%C3%A9e+de+vie+restante" alt="Diagnostic vibratoire, transfert entre bancs et prédiction de la durée de vie restante" />

  <br/>

  <!-- Badges recommandés par GitHub -->
  <p>
    <img src="https://img.shields.io/badge/projet-IND--2-blue?style=for-the-badge" alt="Projet IND-2">
    <img src="https://img.shields.io/badge/licence-MIT-blue?style=for-the-badge" alt="Licence MIT">
  </p>
</div>

---

# Maintenance prédictive à étiquettes rares — IND-2

**Ahmed Douyry · Imane Mekkaoui · Yazid Essoktani**
Master SDIA · ENSET Mohammedia · Intelligence artificielle avancée · 2026-2027

Ce **notebook Jupyter autonome** étudie le diagnostic vibratoire avec peu d’étiquettes sous changement de charge ou de banc. Il compare aussi plusieurs méthodes de prédiction de la durée de vie restante (RUL) sur XJTU-SY et PRONOSTIA.

**[Protocole expérimental](docs/protocole_experimental.md)** · **[Résultats et limites](docs/resultats_et_exigences.md)** · **[Architecture](docs/architecture.md)** · **[Reprise sur une autre machine](docs/reprise.md)**

## Démarrer

Installer Git, Python 3.10 et `uv` pour suivre les commandes ci-dessous. DVC doit disposer du support S3. Les expériences complémentaires ont été vérifiées en CPU avec Python 3.10 et `requirements.reprise.txt`. La livraison CWRU de référence utilise un environnement Linux/Python 3.12 distinct, documenté dans `requirements.lock.txt`.

Depuis la racine du clone, après avoir configuré un accès de lecture au bucket privé Backblaze B2 via un profil AWS ou les variables d’environnement S3 :

```bash
uv tool install 'dvc[s3]'
dvc pull -r b2
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.reprise.txt
python -m unittest discover -s tests -v
```

DVC restaure les dossiers décrits par les pointeurs `.dvc` présents dans le clone. Il faut avoir restauré les entrées avant de relire les checkpoints. Le [guide de reprise](docs/reprise.md) détaille les chemins dans un clone standard et dans une copie structurée sous `data/`, `notebooks/`, `outputs/` et `scripts/`.

## Lire ou reproduire les expériences

Ouvrir `Maintenance_predictive_IND2_complet.ipynb` dans Jupyter ou VS Code et lancer les cellules depuis la racine du projet. Si le notebook est rangé sous `notebooks/`, lancer Jupyter depuis la racine pour que le notebook retrouve les datasets.

| Paramètre | Effet |
| --- | --- |
| `REENTRAINER` | Relance l’apprentissage historique CWRU. Par défaut, les checkpoints enregistrés sont relus. |
| `REENTRAINER_TRANSFERT` | Relance les expériences complémentaires de diagnostic et de pronostic. |
| `REGENERER_CSV_DEPUIS_MAT` | Reconstruit les fenêtres à partir des fichiers MATLAB officiels, avec accès Internet. |
| `UTILISER_GOOGLE_DRIVE` | Monte Drive dans Colab. Renseigner `DOSSIER_PROJET_DRIVE` avec le chemin du projet extrait. |

Pour relire le notebook dans un dossier isolé, depuis la racine du projet :

```bash
scripts_dir=.
if [ -f scripts/executer_notebook.py ]; then
    scripts_dir=scripts
fi
python "$scripts_dir/executer_notebook.py" --sortie reproductions/lecture_ind2
```

Le dossier de sortie doit être neuf ou vide. En lecture, la section historique XJTU-SY réajuste ses baselines de régression. Le lanceur enregistre le notebook exécuté et le rapport `execution.json`. L’option `--reentrainer` relance aussi les apprentissages et compare leurs prédictions aux références.

```bash
python "$scripts_dir/verifier_projet.py"
python "$scripts_dir/verifier_projet.py" --modeles
```

L’audit vérifie les données, les cohortes et les métriques. Avec `--modeles`, il recharge également les checkpoints historiques et ceux du pronostic. Les écarts au-delà de la tolérance sont signalés dans le résultat `executed_with_differences`. Les deux [tables numériques d’audit](reference_metrics/) restent versionnées. Les rapports générés et la présentation restent locaux sous `reports/`.

## Expériences

| Volet | Comparaison |
| --- | --- |
| Diagnostic CWRU | Quatre classes et cinq méthodes, dont Gradient Boosting sur descripteurs, CNN supervisé et trois variantes auto-supervisées. Les tests couvrent les charges 2 et 3 HP. |
| Contrôle CWRU par acquisition | Fichiers entiers affectés à l’apprentissage, à la validation et aux deux tests selon la charge, sur cinq graines. |
| Transfert CWRU → MFPT | Transfert direct, adaptation sur la cible et CNN entraîné uniquement sur les annotations MFPT. |
| Pronostic XJTU-SY | Baselines sur indicateurs, pilote biaxial, pronostic sur les trois régimes et comparaison avec des budgets de 1, 3, 6 et 9 roulements entièrement annotés. |
| Transfert XJTU-SY → PRONOSTIA | Régression évaluée sur onze fins de trajectoires tronquées, avec RMSE en minutes et score NASA. |

Sur CWRU à **5 % d’étiquettes** et **3 HP**, le SSL ajusté obtient en moyenne **91,91 %** de F1 macro et le CNN supervisé **89,56 %**. L’écart apparié est de **+2,35 ± 2,91 points** sur trois graines. Le [bilan scientifique](docs/resultats_et_exigences.md) précise les résultats inter-bancs et les limites de l’économie d’étiquettes.

## Données, références et licence

Les sources et conditions de chaque expérience sont détaillées dans le [protocole](docs/protocole_experimental.md), la [bibliographie](docs/bibliographie.csv) et son [export BibTeX](docs/references.bib). Les acquisitions CWRU proviennent du [CWRU Bearing Data Center](https://engineering.case.edu/bearingdatacenter/download-data-file). Pour reconstruire les fenêtres brutes XJTU-SY, contrôler les six volumes avec les [empreintes publiées dans ce dépôt](docs/xjtu_volumes.sha256).

Le code et la documentation originaux du projet sont distribués sous [licence MIT](LICENSE). Les données et ressources tierces restent soumises à leurs conditions respectives.
