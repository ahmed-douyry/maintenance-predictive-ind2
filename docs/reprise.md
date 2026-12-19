# Reprendre IND-2 sur une autre machine

1. Cloner le dépôt et restaurer les entrées avec `dvc pull -r b2`. Renseigner l’accès B2 dans le profil local. Les hooks fournis sous `.githooks/` peuvent lancer la restauration après une fusion ou un rebase. Pour les activer dans un clone qui n’utilise pas déjà un autre chemin de hooks, exécuter `git config --local core.hooksPath .githooks`.
2. Créer l’environnement décrit dans le [README](../README.md) et exécuter `python -m unittest discover -s tests -v`.
3. Lancer `python executer_notebook.py --sortie reproductions/relecture` pour vérifier la lecture. Utiliser un nouveau dossier et ajouter `--reentrainer` pour une réplication indépendante.
4. Vérifier les écarts de prédiction et les cohortes avec `python verifier_projet.py --modeles`. Le statut de l’audit distingue l’exécution réussie de la concordance numérique.

## Retrouver les fichiers selon l’arborescence

| Élément | Clone standard | Copie structurée |
| --- | --- | --- |
| Notebook | `Maintenance_predictive_IND2_complet.ipynb` | `notebooks/Maintenance_predictive_IND2_complet.ipynb` |
| Entrées compactes | `csv/`, `donnees_transfert/`, `donnees_xjtu_completes/` | Mêmes dossiers sous `data/` |
| Résultats de référence | `sorties_experience/`, `sorties_rul/` et `resultats_*/` | Mêmes dossiers sous `outputs/` |
| Lanceur et audit | `executer_notebook.py`, `verifier_projet.py` | Mêmes scripts sous `scripts/` |

Dans une copie structurée, ajouter `scripts/` devant les deux scripts des étapes 3 et 4. Les pointeurs DVC définissent les dossiers à restaurer. Depuis Colab, `DOSSIER_PROJET_DRIVE` désigne la racine du projet extrait.

## Relancer un seul volet

```bash
python -m extensions.acquisitions reproductions/cwru_groupes
python -m extensions.mfpt_cible reproductions/mfpt_cible
```

Pour l’étude XJTU-SY par roulement, passer le dossier contenant `acquisitions.csv` et `signaux.npz` au module `extensions.xjtu_complet`. Dans un clone standard :

```bash
python -m extensions.xjtu_complet trajectoires donnees_xjtu_completes reproductions/xjtu_par_roulement
```

Dans une copie structurée, utiliser `data/donnees_xjtu_completes` comme entrée. Employer un nouveau dossier de sortie pour chaque relance.

Pour recalculer les tableaux scientifiques dans `reports/analyse_scientifique/`, lancer `python -m extensions.analyse` depuis la racine. Conserver les rapports et les notes de présentation dans `reports/` si vous souhaitez les consulter localement.

[Protocole expérimental](protocole_experimental.md) · [Résultats et limites](resultats_et_exigences.md)
