# RASSID : combien un assureur doit-il mettre de côté ?

**[Ouvrir la page interactive](https://abdellahelkhamlichi.github.io/rassid-insurance-reserving/)**

Un sinistre peut se payer sur dix ans. Chaque 31 décembre, l'assureur doit dire ce que ses anciens sinistres coûteront encore, et avec
quelle certitude. RASSID répond avec les méthodes actuarielles et un modèle qui apprend de centaines d'assureurs, puis compare chaque
réponse à ce qui a vraiment été payé.

**Le constat de départ :** les « fourchettes à 90 % » habituelles ne contenaient que 61 % à 65 % des résultats réels. RASSID mesure son
incertitude sur de vraies erreurs passées et fait mieux, mais sa première promesse a échoué elle aussi, et c'est écrit ici.

*English version: [README.md](README.md)*

## Résultats

<!-- results -->
| Question | Résultat |
| --- | --- |
| Erreur face au chain-ladder, dix inventaires | 0,83 (95 % : 0,79 à 0,92) ; provisions des assureurs 0,97 |
| Même mesure au 31 décembre 2007, données toutes nouvelles | 0,75 ; assureurs 1,11 |
| Écart habituel avec la provision nécessaire | 17 % ; assureurs 22 %, chain-ladder 20 % |
| Résultats dans la fourchette à 90 % | Mack 61 %, bootstrap 65 %, RASSID 80 % : **moins que promis** |
| Après une correction faite a posteriori | 83 % sur dix dates, 89 % à la dernière |
| Résultats publiés reproduits | Mack sur 199 triangles sur 200, bootstrap sur 189 |
| Face à un réseau de neurones (test non aveugle) | erreur moyenne 5,1 %, DeepTriangle 5,6 % |
<!-- /results -->

Les méthodes et cinq attentes ont été [enregistrées](docs/protocol.md) avant l'ouverture des données 1998-2007. Quatre sont confirmées, une
ne l'est pas. Détail complet, en anglais : [rapport de validation](docs/validation_report.md).

## Ce que contient le projet

- Chain-ladder, Mack, bootstrap ODP, Bornhuetter-Ferguson, Cape Cod, crédibilité de Bühlmann-Straub et un modèle bayésien, vérifiés sur des
  résultats publiés.
- Un modèle de panel : régression robuste et LightGBM, entraînés sur la façon dont les estimations passées ont été corrigées.
- Un test sur dix inventaires réels, de 1998 à 2007, chaque date n'utilisant que ce qui était connu.
- Un simulateur de sinistres qui montre pourquoi chaque méthode échoue : hausse des prix, règlements plus rapides, dossiers plus prudents.
- Des scénarios d'inflation, et le passif IFRS 17 au titre des sinistres survenus, avec son tableau de variation.
- Une API, une page interactive et un rapport PDF de deux pages, en français ou en anglais ([exemple](docs/examples/rapport_provision_fr.pdf)).

## Lancer

```bash
docker compose up            # API : http://localhost:8000/docs, page : http://localhost:8080
```

Sans Docker : `pip install -e ".[dev]"`, puis `rassid download`, `rassid serve` et `rassid pdf --language fr`. `make all` recalcule tous les
chiffres en trois minutes environ.

## Limites

Assureurs américains ayant existé de 1997 à 2016, nets de réassurance, survenances jusqu'en 2007. En 2000-2001 et en responsabilité médicale,
les provisions des assureurs étaient meilleures que les nôtres. Ne convient pas pour fixer de vraies provisions.

Réalisé par Abdellah El Khamlichi, master Finance, Actuariat et Data Science.
