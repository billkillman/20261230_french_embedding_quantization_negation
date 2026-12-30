# La quantification d'embeddings français (int8, int4, binaire) inverse-t-elle des décisions fines de négation que le score de recherche ne révèle pas ?

> **En bref.** Sur ces triplets français faciles, le binaire inverse peu de décisions et l'int8 aucune : l'hypothèse n'est pas confirmée. Le test manque de puissance sur de vraies négations fines, donc l'effet de la source n'est ni confirmé ni réfuté. taux d'inversion (triplets) : 0,0533 [0,03 ; 0,0833] pour troncature 256, contre 0 [0 ; 0] pour Solon float32 (300 exemples de test, échelle réduite, chiffres indicatifs).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

Pour gagner de la place, un moteur de recherche sémantique compresse souvent les vecteurs qui représentent les textes : 8 bits, 4 bits ou même 1 bit par nombre au lieu de 32. On vérifie ici, en français et avec l'encodeur Solon, si cette compression fait basculer des décisions fines, par exemple distinguer une phrase de sa négation, alors que le score de recherche habituel bouge à peine. On compte la part des décisions qui changent par rapport aux vecteurs en pleine précision. On la compare à un plancher de bruit, obtenu en recalculant simplement les mêmes vecteurs, et on regarde en parallèle la perte de nDCG@10. La comparaison indique s'il faut écarter un index binaire seul et préférer l'int8 ou un reclassement int8.

**Hypothèse testée.** Sur des triplets français (ancre, même sens, sens contredit), la quantification binaire d'un encodeur Solon inverse au moins 10 % des décisions de proximité par rapport au float32 (contre moins de 3 % pour int8), alors que le nDCG@10 de recherche en conserve plus de 95 %.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | Solon float32 | Embeddings compressés (int8, int4, 1 bit, troncature, binaire + reclassement int8) |
| **Principe** | Encodeur Solon en pleine précision (float32), similarité cosinus ; décision de référence pour chaque triplet et classement de référence en recherche. | Mêmes vecteurs compressés après coup : quantification scalaire int8 et int4, binarisation par signe avec similarité de Hamming, troncature des dimensions, et binaire suivi d'un reclassement int8 du top 20. |
| **Mise en œuvre** | sentence-transformers charge OrdalieTech/Solon-embeddings-large-0.1, encodage normalisé en float32, max_seq_length 256, similarité cosinus numpy. | Numpy pur : int8/int4 symétriques avec échelle par dimension estimée sur les vecteurs du jeu (percentile 99,9), binaire = signe de chaque coordonnée et produit scalaire sur ±1, troncature à 512 et 256 dimensions renormalisées ; reclassement du top 20 binaire par produit int8. Tests de significativité par bootstrap des taux d'inversion. |
| **Modèles** | [`OrdalieTech/Solon-embeddings-large-0.1`](https://huggingface.co/OrdalieTech/Solon-embeddings-large-0.1) | [`OrdalieTech/Solon-embeddings-large-0.1`](https://huggingface.co/OrdalieTech/Solon-embeddings-large-0.1) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>facebook/xnli"] --> S["Même découpage<br/>300 exemples de test"]
    S --> R["Référence<br/>Solon float32"]
    S --> N["Nouvelle approche<br/>Embeddings compressés int8, int4, 1 bit, troncature, binair…"]
    R --> M["Mêmes métriques<br/>exactitude des triplets, nDCG@10, taille relative au float32, taux d'…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`facebook/xnli`](https://huggingface.co/datasets/facebook/xnli) (configuration `fr`), évaluation sur le découpage `test` (300 exemples). Triplets construits avec la prémisse comme ancre, l'hypothèse entailment comme même sens et l'hypothèse contradiction comme sens modifié, avec un sous-ensemble filtré sur marqueurs de négation (ne… pas, aucun, jamais) ; PAWS-X teste les distinctions fines de structure ; Syntec donne un score de recherche français réglementaire, pour comparer la perte de score à la perte de décisions.
- **Écarts avec des données réelles** : Textes traduits, courts et génériques ; contradictions pas toujours des négations et souvent plus faciles que NevIR ; Syntec ne compte que 90 articles, trop peu pour éprouver le binaire à grande échelle ; pas de domaine financier ni de montants ; pas de contrôle anglais NevIR.
- **Déroulé** : On construit des triplets à partir de XNLI fr (test) : la prémisse sert d'ancre, l'hypothèse entailment de texte de même sens, l'hypothèse contradiction de texte de sens modifié, et une hypothèse neutre d'une autre prémisse de témoin grossier. Un sous-ensemble est filtré sur les marqueurs de négation. On y ajoute des paires PAWS-X fr (test) équilibrées par étiquette, décidées par un seuil réglé sur le float32, et le corpus Syntec avec ses requêtes jugées pour le nDCG@10. Solon-large encode une seule fois tous les textes en float32 normalisé (longueur choisie pour garder 95 % des textes entiers). Int8, int4, binaire, binaire + reclassement int8 du top 20 et troncatures 512 et 256 compressent ensuite ces mêmes vecteurs. Pour chaque format, on calcule le taux d'inversion par rapport au float32 (global, négation, témoin, paires), l'exactitude des triplets, le nDCG@10, sa rétention et la taille relative, avec des intervalles bootstrap à 95 %. Pour le float32, le taux d'inversion est le plancher de bruit obtenu en ré-encodant les triplets par lots de 3.
- **Deux échelles, un seul code** : l'échelle réduite (300 exemples, CPU, 6 min) valide la mécanique ; l'échelle complète n'a pas été exécutée (délai dépassé (1200 s pour une cellule) (cellule 45, section reference)) : résultats indicatifs.

![À gauche, la longueur en mots des ancres, des textes de même sens et des textes de sens m…](figures/data_overview.png)

*À gauche, la longueur en mots des ancres, des textes de même sens et des textes de sens modifié (des courbes proches = la longueur ne trahit pas le sens). À droite, le nombre de triplets par type de changement.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| taux d'inversion (triplets) ★ | Part des triplets dont la décision « l'ancre est plus proche du même sens » diffère du float32 ; pour le float32, part des décisions changées par un simple ré-encodage (bruit numérique). | plus bas |
| taux d'inversion (négation) | Même taux, restreint aux triplets dont le texte modifié contient une négation. | plus bas |
| taux d'inversion (témoin grossier) | Taux d'inversion quand le second texte est sans rapport : il doit rester proche de zéro. | plus bas |
| taux d'inversion (paires à seuil) | Part des décisions « même sens » par seuil de similarité (PAWS-X) qui changent par rapport au float32. | plus bas |
| exactitude des triplets | Part des triplets où l'ancre est plus proche du texte de même sens que du texte de sens modifié. | plus haut |
| nDCG@10 | Qualité du classement des 10 premiers passages renvoyés pour une requête, entre 0 et 1. | plus haut |
| rétention du nDCG@10 | nDCG@10 du format compressé divisé par celui du float32 (1 = aucune perte). | plus haut |
| taille relative au float32 | Place occupée par un vecteur stocké, rapportée à celle du float32. | plus bas |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | exactitude des triplets ↑ | nDCG@10 ↑ | taille relative au float32 ↓ | taux d'inversion (triplets) ★ ↓ | taux d'inversion (négation) ↓ | taux d'inversion (témoin grossier) ↓ | taux d'inversion (paires à seuil) ↓ | rétention du nDCG@10 ↑ | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|---|---|
| Solon float32 (référence) | **0,873 [0,833 ; 0,91]** | 0,87 [0,823 ; 0,912] | 1 | **0 [0 ; 0]** | — | — | — | — | 0,15 |
| int8 (nouvelle approche) | **0,873 [0,833 ; 0,91]** | 0,87 [0,823 ; 0,912] | 0,25 | **0 [0 ; 0]** | 0 [0 ; 0] | 0 [0 ; 0] | 0 [0 ; 0] | 1 [1 ; 1] | 0,17 |
| int4 (nouvelle approche) | 0,853 [0,81 ; 0,89] | **0,87 [0,823 ; 0,909]** | 0,125 | 0,02 [0,00667 ; 0,0367] | 0,0291 [0 ; 0,068] | 0 [0 ; 0] | 0,01 [0 ; 0,025] | 1 [0,975 ; 1,03] | 0,17 |
| binaire 1 bit (nouvelle approche) | 0,853 [0,81 ; 0,89] | 0,856 [0,803 ; 0,904] | **0,0312** | 0,04 [0,0167 ; 0,0633] | 0,0291 [0 ; 0,068] | 0 [0 ; 0] | 0,075 [0,04 ; 0,11] | 0,985 [0,958 ; 1,01] | 0,64 |
| binaire + reclassement int8 (top 20) (nouvelle approche) | **0,873 [0,833 ; 0,91]** | 0,867 [0,817 ; 0,912] | 0,281 | **0 [0 ; 0]** | 0 [0 ; 0] | 0 [0 ; 0] | 0 [0 ; 0] | 0,997 [0,989 ; 1] | 0,68 |
| troncature 512 (nouvelle approche) | 0,87 [0,83 ; 0,907] | 0,847 [0,795 ; 0,893] | 0,5 | 0,03 [0,0133 ; 0,05] | 0,0388 [0,00971 ; 0,0777] | 0 [0 ; 0] | 0,02 [0,005 ; 0,04] | 0,974 [0,942 ; 1] | 0,14 |
| troncature 256 (nouvelle approche) | 0,86 [0,82 ; 0,9] | 0,805 [0,75 ; 0,855] | 0,25 | 0,0533 [0,03 ; 0,0833] | 0,0777 [0,0291 ; 0,126] | 0 [0 ; 0] | 0,04 [0,015 ; 0,07] | 0,926 [0,889 ; 0,965] | 0,14 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Valeur de chaque métrique par approche](figures/comparison.png)

*Valeur de chaque métrique par approche (★ : métrique principale, à minimiser) ; les barres d'erreur donnent l'intervalle de confiance à 95 % sur 300 exemples de test.*

![Part des décisions qui changent par rapport au float32, pour chaque format et chaque type…](figures/flips_by_subset.png)

*Part des décisions qui changent par rapport au float32, pour chaque format et chaque type de décision (barres d'erreur : IC à 95 %). Un témoin grossier bas et une négation haute signalent des dégâts propres aux distinctions fines. Pointillés : seuils de 3 % et 10 %.*

![À gauche, les écarts de similarité en float32](figures/margin_analysis.png)

*À gauche, les écarts de similarité en float32 : fins (sens modifié) et grossiers (texte sans rapport). À droite, le taux d'inversion selon le quintile de l'écart fin : si les inversions se concentrent sur les petits écarts, l'explication par les angles est soutenue.*

**Lecture** (confiance moyenne). À l'échelle réduite (300 triplets XNLI français, 200 paires, 90 passages), la comparaison est équitable : mêmes vecteurs, mêmes exemples, formats compressés après coup. Le binaire inverse environ 4 % des décisions (intervalle 1,7 à 6,3 %), loin des 10 % de l'hypothèse. L'int8 n'en inverse aucune sur 300 triplets, et le binaire garde environ 98 % du nDCG@10. L'hypothèse n'est donc pas confirmée sur ces données. Ces triplets sont faciles (exactitude float32 de 0,87) et la sous-population de négation est petite (103 triplets), donc ce résultat ne réfute pas l'effet de la source sur des négations fines. Le reclassement et la latence ne sont pas informatifs sur un corpus de 90 passages. Le test sur données internes est nécessaire pour trancher.

## Ce qu'il faut retenir

**Réserves**

- « int8 sans inversion » signifie ici moins d'environ 1 % d'inversions sur 300 triplets, pas exactement zéro. Le plancher de bruit à 0 ne prouve pas que l'int8 soit équivalent au float32 sur d'autres données.
- Ces chiffres ne montrent pas que le reclassement du top 20 corrige les erreurs du binaire. Ils montrent seulement que l'int8 est fidèle au float32. L'affirmation de la source reste non testée ici.
- Le faible taux d'inversion du binaire (environ 4 %) vaut pour des contradictions XNLI traduites, pas pour des négations fines. Il ne réfute pas l'effet de la source (environ 30 % sur NevIR). La question reste ouverte pour le français et pour les documents contractuels.

**Limites**

- Les textes XNLI et PAWS-X sont traduits, courts et génériques, et les contradictions ne sont pas toujours des négations : le sous-ensemble « négation » repose sur une simple expression régulière.
- Syntec ne compte que 90 articles : la rétention du nDCG@10 y est fragile et n'éprouve pas le binaire à grande échelle.
- Le plancher de bruit ne mesure qu'une source de variation (la taille de lot sur le même matériel) ; d'autres matériels ou versions de bibliothèques peuvent produire un bruit différent.
- L'échelle de quantification est estimée sur les vecteurs de l'expérience elle-même, et il n'y a ni montants ni domaine de services financiers dans les données publiques.
- La latence binaire est mesurée en numpy, sans instruction matérielle de comptage de bits : elle est pessimiste.

**Pistes d'amélioration**

- La rétention du nDCG@10 du binaire (proche de 1) repose sur 90 passages et 100 requêtes, et son intervalle inclut 1. Elle est peu informative sur ce qui se passerait avec un index de grande taille.
- Les latences affichées ne disent rien sur le gain de vitesse du binaire en production. Seul le gain de stockage (1/32) est fiable.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `anchor` | string | Requête ou texte de référence |
| `same_meaning` | string | Texte de même sens que l'ancre |
| `changed_meaning` | string | Texte ne différant que par négation, exclusion, montant ou antonyme |
| `change_type` | string | negation, exclusion, number ou antonym |
| `query` | string | Requête de recherche (jeu de recherche) |
| `passage` | string | Passage candidat |
| `relevance` | int | Jugement de pertinence 0/1 |

Volume conseillé : 500 à 1 000 triplets par type de changement et un corpus d'au moins 10 000 passages avec 200 requêtes jugées.

**Conditions pour que la comparaison soit concluante**

- Au moins 300 triplets par type de changement (négation, exclusion, montant, antonyme), validés par deux relecteurs.
- Corpus de recherche d'au moins 10 000 passages issus des documents réellement indexés, pour éprouver le binaire.
- Requêtes réelles avec jugements de pertinence pour au moins 200 requêtes.
- Inclure des paires à montants et seuils proches typiques des documents contractuels.
- Conserver les vecteurs float32 de référence calculés avec le même modèle et la même version.
- Anonymiser les textes et exclure les données personnelles.

**Constituer l'extraction.** Extraire des passages de documents internes déjà indexés ; faire écrire ou générer puis valider par deux relecteurs des paires minimales par type de changement ; constituer des requêtes avec passages pertinents par échantillonnage de requêtes réelles.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : Taux d'inversion par type de changement, nDCG@10 et rappel@20 par format, gain de stockage, part des réponses de génération modifiées.

**Garde-fous.** Aucune donnée personnelle dans les paires ; paires écrites ou validées par deux relecteurs ; ne pas adopter un format avec flip_rate non significativement proche du float32 sur les montants et négations. En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle réduite) : métriques, intervalles, latences, versions et machine |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [Small Vectors, Lost Meaning: Why Embedding Compression Reverses Fine-Grained Decisions that Benchmarks Miss](https://arxiv.org/abs/2612.43014)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [orionweller/NevIR](https://huggingface.co/datasets/orionweller/NevIR) | Hugging Face, libre | Négation en recherche, anglais. | Anglais seulement, n'apprend rien sur Solon. |
| [mteb/MIRACLRetrieval](https://huggingface.co/datasets/mteb/MIRACLRetrieval) | Hugging Face, libre | Grand corpus français avec qrels. | Corpus trop volumineux à encoder en 20 min sur CPU. |
| [vidore/vidore_v3_finance_fr](https://huggingface.co/datasets/vidore/vidore_v3_finance_fr) | Hugging Face, libre | Pages financières françaises avec questions. | Pages longues, coût d'encodage trop élevé sur CPU et pas de paires minimales. |
| [Hartmann et al. 2021 (négation, XNLI)](https://github.com/mahartmann/negationminpairs) | téléchargement libre | Paires minimales de négation en français. | Hors Hub, format et licence non vérifiés ; piste pour la suite. |

**Licences**

- Jeu de données `facebook/xnli` : voir sa fiche
- `OrdalieTech/Solon-embeddings-large-0.1` : mit
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **Embedding** | Vecteur de nombres qui représente le sens d'un texte ; deux textes proches ont des vecteurs proches. |
| **Quantification** | Arrondir chaque nombre du vecteur sur moins de bits (8, 4 ou 1) pour réduire la place occupée. |
| **Distance de Hamming** | Nombre de bits qui diffèrent entre deux codes binaires ; elle sert à comparer des vecteurs réduits à leurs signes. |
| **Triplet** | Trois textes : une ancre, un texte de même sens et un texte de sens modifié (contredit ou nié). |
| **Taux d'inversion** | Part des décisions qui changent quand on remplace les vecteurs pleine précision par leur version compressée. |
| **Plancher de bruit** | Taux d'inversion obtenu en recalculant les mêmes vecteurs float32 avec une autre taille de lot : ce que le seul bruit de calcul produit. |
| **nDCG@10** | Score de recherche qui récompense les passages pertinents placés en tête des 10 premiers résultats. |
| **Bootstrap** | On retire des exemples au hasard, avec remise, de nombreuses fois pour voir à quel point un chiffre dépend de l'échantillon. |
| **Reclassement** | Retrier les premiers candidats d'une recherche rapide avec un format plus précis. |
