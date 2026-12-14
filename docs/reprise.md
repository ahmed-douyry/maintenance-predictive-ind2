# Reprendre IND-2 après un git pull

Le dépôt contient les fenêtres biaxiales nécessaires à l’entraînement complet. Les six archives RAR originales sont conservées localement dans `donnees_brutes/xjtu_sy/` sur la machine de préparation. Pour les récupérer sur une autre machine, le README donne la distribution des auteurs et les six empreintes. Pour relire les résultats, les fichiers suivis par Git suffisent.

## Prompt à copier dans l’autre compte

> Reprends le dépôt maintenance-predictive-ind2 pour le Master SDIA de l’ENSET Mohammedia, après mon git pull sur main. Lis README.md, docs/protocole_experimental.md, docs/resultats_et_exigences.md et les preuves sous verification/. Vérifie le commit courant, l’état Git et les versions Python avant tout calcul.
>
> La question est de savoir si le SSL réduit réellement le coût des étiquettes et si le transfert survit à un changement de charge ou de banc. Tu disposes du CWRU historique, d’un contrôle CWRU sur acquisitions disjointes à cinq graines, du diagnostic CWRU → MFPT avec CNN cible seule, du pronostic brut sur 15 roulements XJTU-SY et du transfert XJTU-SY → PRONOSTIA. Conserve les dossiers de résultats. Ne modifie pas l’article scientifique.
>
> Reproduis d’abord les tests et le rapport avec `python -m unittest discover -s tests -v` et `python verifier_projet.py --modeles`. Pour les ajouts, utilise Python 3.10 et requirements.reprise.txt. Relis le notebook avec `python executer_notebook.py`. Pour une réplication indépendante de bout en bout, lance `python executer_notebook.py --reentrainer --sortie reproductions/replication_independante` dans un dossier neuf. Consigne l’environnement et compare les prédictions par identifiant. Les versions de la livraison historique sont distinctes. Documente tout écart de reproduction, en particulier pour le Gradient Boosting.
>
> Mets à jour le tableau « Exigence du professeur | Implémentation | Preuve | Résultat | Statut » à partir des mesures effectivement vérifiées. Distingue les fenêtres annotées, les acquisitions et les roulements. Distingue les trois régimes XJTU-SY et les onze fins de trajectoires tronquées PRONOSTIA. Pour NASA, garde l’erreur prédite moins réelle en minutes, les dénominateurs 13 et 10 et toutes les observations. Si tu approfondis la rareté réelle, fixe d’abord un protocole par nombre de roulements entièrement annotés sur le train, avec test réservé, puis compare au masquage actuel des acquisitions. Cette extension reste à exécuter. Conserve les résultats négatifs et les limites dans la synthèse.
