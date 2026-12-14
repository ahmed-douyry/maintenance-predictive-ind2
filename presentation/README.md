# Présentation scientifique IND-2

Auteurs : **Ahmed Douyry, Imane Mekkaoui et Yazid Essoktani**. Master SDIA, ENSET Mohammedia, IA avancée, année 2026-2027.

- [PowerPoint modifiable avec notes](SDIA2026_IND-2_Douyry_Mekkaoui_Essoktani_presentation.pptx)
- [Présentation PDF](SDIA2026_IND-2_Douyry_Mekkaoui_Essoktani_presentation.pdf)
- [Discours, questions probables et références détaillées](IND-2_notes_orales.pdf)
- [Aperçu](apercu.png)
- [Version Canva historique du volet CWRU](https://www.canva.com/design/DAHcJghkJcM/edit)

Les 15 diapositives sont au format 16:9. Les durées indiquées totalisent 12 minutes ; les réponses aux questions sont séparées du discours. Les notes sont intégrées aux 15 diapositives du PowerPoint et conservées dans le PDF complémentaire.

La diapositive 14 utilise la RMSE moyenne sur les trois régimes XJTU-SY à 5 % des acquisitions. La note 15 compare les méthodes à trois roulements annotés. [Par acquisition](../resultats_xjtu_complets/scores.csv) · [Par roulement](../resultats_xjtu_trajectoires/scores.csv) Les diapositives 14 et 15 intègrent le diagnostic sur MFPT et les résultats de pronostic XJTU-SY et PRONOSTIA. Le résultat principal reste conditionnel : à 5 % sur la charge 3, SSL ajusté moins CNN = **+2,35 ± 2,91 points**, sans supériorité générale sur la baseline spectrale. Les barres représentent des écarts-types entre trois graines.

## Sources des visuels

| Visuel | Nature et provenance | Usage |
| --- | --- | --- |
| Roulement SKF | Photographie réelle de Hannes Grobe, [Kugellager1 hg.jpg](https://commons.wikimedia.org/wiki/File:Kugellager1_hg.jpg), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | Couverture, illustration industrielle générique. Ne représente pas le roulement de l’expérience CWRU. Image réduite sans retouche. |
| Roulement annoté | Image fournie par l’utilisateur, « Roulement à billes en acier annoté.png » | Illustration pédagogique réaliste. Provenance photographique non établie ; ne pas la présenter comme une photographie du banc CWRU. |
| Banc expérimental CWRU | [Photo officielle et description de l’université](https://engineering.case.edu/bearingdatacenter/apparatus-and-procedures) | Données CWRU. Repères moteur, capteur de couple et dynamomètre ajoutés avec des éléments modifiables. |
| Vue éclatée | Rendu 3D de Niabot, [Ball-bearing-plain.png](https://commons.wikimedia.org/wiki/File:Ball-bearing-plain.png), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | Conclusion, illustration mécanique. Ce n’est pas une photographie ni un résultat expérimental. Image réduite sans retouche. |
| Signaux et augmentations | Fenêtre réelle source `105_0`, et code exact `augment` du notebook | Données et méthode. |
| Activations du CNN | Checkpoint `ssl_finetune_s17_p020.pt`, fenêtre source `105_0` | Sorties des trois blocs, dimensions 16×256, 32×64 et 64×32. Échelle propre à chaque carte. Aucune interprétation physique des canaux revendiquée. |
| Graphiques et matrice | Métriques et prédictions enregistrées du notebook | Tous les résultats chiffrés restent issus de l’expérience réelle. |

Les éléments de texte, formes, flèches et graphiques principaux sont modifiables. Les photographies et cartes d’activation restent des images. Les sources détaillées figurent aussi dans les notes. Les droits des éléments externes restent ceux indiqués par leurs auteurs.

Le PPTX est le fichier source employé pour créer la version Canva. Le rendu PDF initial provient de LibreOffice. La page 14 et les deux dernières pages des notes ont été actualisées avec les résultats de la reprise. L’export natif Canva et l’affichage dans Microsoft PowerPoint ne sont pas annoncés comme vérifiés. Le lien Canva peut exiger une connexion et un accès autorisé.

Assistance IA : aide au code, à la structuration du notebook, à l’analyse, à la conception des diapositives et aux vérifications techniques. Les auteurs doivent comprendre et valider le contenu présenté.
