# PROCOM : analyser la sparsité d'un LLM avec des Activation Oracles

*Fichier de contexte pour Claude Code, état au 28/12/2026. Peut servir de base à un `CLAUDE.md` à la racine du dépôt. **Mis à jour avant chaque push** : la carte (§0) et le journal (§6) doivent suffire pour savoir quoi ouvrir, sans relire tout le dépôt.*

Équipe : Léo Beaumont, Maxime Philippon (Max), Mouad Chouki (Momo), Raphaël Azancot (Raph). Encadrant : Bastien Pasdeloup. Fin du projet : mars 2027 (revue 2 en S16, revue 3 en S25).

Dépôt : https://github.com/2MOData/LLM-Activation-Sparsity-Analysis-with-Oracle-Activations-A-Research-and-Experimental-Project (README et code en anglais, une branche par tâche puis PR vers `main`).

---

## 0. Carte du dépôt (à lire avant d'ouvrir un fichier)

| Chemin | Rôle | Symboles clés / à savoir |
|---|---|---|
| `src/procom/oracle/aobench.py` | AObench + oracle | `ask_oracle`, `ask_oracle_about_activations` (activations fournies, ex. lues d'un fichier), `shifted_window`, `sparse_target` (cible coupée par TEAL, oracle dense), `run_sweep(..., sparsity_target, n_dense_tokens)`/`judge_sweep` (reprise), `LocalJudge`, `collect_results`, `collect_sparsity`, `aggregate_scores(index=...)`, `plot_sweep`, `plot_sparsity_sweep` |
| `src/procom/dataset/` | jeu de données à 4 thèmes (`facts`, `context`, `arithmetic`, `predictable`), 420 exemples, généré par code (Max) | `python -m procom.dataset.build_all` écrit `data/concepts/` (`<thème>.jsonl`, `all.jsonl`, `all.csv`, `stats.json` ; ignoré par Git, se reconstruit à l'identique) ; `python -m procom.dataset.validate` ; `schema.py` (`Example`, `OracleQuestion`, `THEMES`, `check_schema`) ; `tokens.py` (cache du tokenizer, `data/concepts/token_cache.json`) ; `chat_format.py` (`USER_INSTRUCTION`, `to_conversation` : format des prompts, §2) ; `filter_with_model.py` (exactitude du modèle dense, GPU ; fait en partie double emploi avec la vérification du script ci-dessous) ; voir §2 et §3 |
| `scripts/save_dataset_activations.py` + `scripts/slurm/save_dataset_activations.sbatch` | activations du jeu de données + vérification des réponses du modèle, **dense et aux 4 niveaux TEAL** (Max ; niveaux sparses : Léo, 17/12), **lancé sur le cluster** | `--targets` (défaut `0 25 40 50 60`, 0 = dense, toujours en premier), `--n-dense-tokens` (3), `--input` (défaut `data/concepts/all.jsonl`), `--limit`, `--prepare`, `--themes`, reprise ; un dossier par niveau dans `outputs/dataset_activations_sparse/{dense,target_25,...}/` : `activations/` (format de `procom.activations`), `validations/`, `validation.jsonl`, `all_validated.jsonl`, `summary.json`, et pour un niveau sparse `sparsity/` + sparsité et KL dans les validations ; voir §3 « Activations sparses du jeu ». Run dense du 12/12 (ancienne version, `--targets 0`, dossier `outputs/dataset_activations/` à plat) ; **run des 5 niveaux fait le 17/12** (§3) |
| `scripts/run_oracle_on_dataset.py` + `scripts/slurm/run_oracle_on_dataset.sbatch` | évaluation de l'oracle v3 sur les activations sauvegardées (dense + 4 niveaux TEAL, 3 fenêtres, option `--mode delta` pour Δv ; Max, 28/12), **lancé sur le cluster** | `--targets` (défaut `0 50 25 40 60`), `--starts` (défaut `21 16 26`), `--batch-size` (16), `--mode` (`activations`/`delta`), `--include-candidates`, `--only-dense-correct`, `--limit`, `--prepare`, reprise atomique par exemple ; bf16 strict (refuse toute quantification) ; réponses texte + scoring `logit(Yes) − logit(No)` (`run_binary_evaluation`) + AUROC ; sorties dans `outputs/oracle_dataset_eval/` ; **run complet des 15 combinaisons fait le 28/12** (§3) |
| `src/procom/sparsity/` | TEAL avec les seuils de RoShift (`teal.py`) | `sparsify(model, target, n_dense_tokens=3, per_token=False, record=None)` (bloc `with`, donne un `SparsityRecord` : `overall`, `per_layer`, `per_projection`, `per_token`, `per_projection_token` (couche × projection × token), `n_passes`), `new_record` (cumuler plusieurs blocs), `load_thresholds`, `tokens_to_cut` ; voir §3 |
| `src/procom/activations/` | extraction et enregistrement des activations lues par l'oracle (`saving.py`) | `save_activations`, `load_activations`, `extract_activations`, `tokenize_prompt` (option `continue_final_message` : tour assistant laissé ouvert), `adapters_disabled`, `PROJECT_WINDOWS` / `PROJECT_LAYERS` ; format au §2. La règle `activations/` de `.gitignore` (données) a une exception `!src/procom/activations/` |
| `scripts/aobench_layer_sweep.py` + `scripts/slurm/` | exp. 1 sur cluster | modèle de script : argparse, `--limit`, `--prepare`, reprise |
| `scripts/aobench_sparsity_sweep.py` + `scripts/slurm/aobench_sparsity_sweep.sbatch` | exp. 2 : AObench sur cible coupée par TEAL | `--targets` (0 = dense), `--starts`, `--n-dense-tokens`, `--check` ; un dossier par réglage ; voir §3 |
| `notebooks/tutorial_colab_oracle.ipynb` | tuto Colab, **gabarit de style des notebooks** | anglais, badge Colab, §0 Setup identique, hooks retirés dans `finally` |
| `notebooks/tutorial_saving_activations.ipynb` | démo de l'enregistrement des activations + vérification avec l'oracle v3 | voir §3 |
| `notebooks/tutorial_teal_sparsity.ipynb` | démo de `procom.sparsity` : réponses dense / sparse et sparsité mesurée sur 2 exemples | voir §3 |
| `notebooks/aobench_layer_window_sweep.ipynb` | exp. 1 en notebook | = script ci-dessus |
| `notebooks/sparsity_rates_teal_wina.ipynb` | démonstrateur : lire la sparsité réalisée TEAL / WINA sur 2 exemples | voir §3 ; `neuron_scores`, `calibrate_thresholds`, `run_sparse` |
| `notebooks/test_base_thresholds.ipynb` | test : les seuils TEAL de Qwen3-8B-Base (RoShift) marchent-ils sur Qwen3-8B ? | voir §3 ; `sparsify(target)`, `mac_sparsity` |
| `notebooks/test_dense_tokens.ipynb` | test : combien de premiers tokens laisser intacts (`n_dense_tokens`) ? | voir §3 |
| `RoShift_thresholds/` | seuils TEAL de Qwen3-8B-Base (cibles 25, 40, 50, 60 %) | 1 CSV par cible, 1 ligne par couche, 1 seuil par projection |
| `results/aobench_layer_sweep/` | résultats exp. 1 | `README.md` résume tout, CSV + figures |
| `results/aobench_sparsity_sweep/` | résultats exp. 2 (AObench sur cible coupée) | `README.md` résume tout ; `stats_per_setting.csv` (IC, écart au dense apparié), `answers_changed.csv`, `sparsity.csv`, figures, `scripts/` (load, stats, figures) ; sorties brutes dans `raw/` (ignoré) |
| `results/dataset_activations_sparse/` | résultats du run des 5 niveaux sur le jeu (dense + TEAL 25-60 %) : sparsité mesurée, exactitude, KL, cosinus, vérifications | `README.md` résume tout (définitions, limites) ; `per_level.csv`, `per_theme.csv`, `per_example.csv`, `sparsity_per_layer_theme.csv`, `checks.json`, `figures/` (figures de l'article), `scripts/` (`check`, `load`, `stats`, `figures`) ; sorties brutes dans `raw/` (ignoré) |
| `results/dense_token/` | résultats bruts du test des premiers tokens (T4, 8 bits) | `results.csv` (une ligne par prompt et réglage), `sparsity_by_position.csv`, figures ; lecture au §3 |
| Article (Overleaf, hors dépôt) | rédaction en LaTeX, gabarit NeurIPS 2026 `[preprint]` | état au §3 « Article » |
| `tests/` | `test_aobench.py` (utilitaires purs, `sparse_target` avec un faux AObench), `test_activations.py` (fichiers safetensors, sans modèle), `test_teal.py` (seuils, règle des tokens, moyennes MAC, sans modèle), `test_dataset.py` (jeu reproductible et valide, 420 exemples), `test_save_dataset_activations.py` (utilitaires du script, sans modèle), `test_run_oracle_on_dataset.py` (parsing, AUROC, reprise, sans modèle), `test_imports.py` | `uv run pytest` |

Sorties locales dans `outputs/` (ignoré par Git).

---

## 1. Le but du projet

### Le constat
Les méthodes de **sparsité d'activation** (TEAL, WINA...) accélèrent un LLM en mettant à zéro les activations jugées peu utiles. On mesure leur coût avec des métriques de **sortie** : perplexité, KL entre sorties dense et sparse, exactitude. Ces métriques ne disent pas **quelle information interne** est perdue, ni **à quelle couche**.

### L'idée
Un **Activation Oracle** (Karvonen et al., [arXiv:2512.15674](https://arxiv.org/abs/2512.15674)) est un LLM (un LoRA sur le modèle cible lui-même) entraîné à lire le flux résiduel d'un modèle et à répondre en langage naturel à des questions sur son contenu.

On interroge l'oracle sur les activations **denses**, puis sur les activations **sparses** (après coupure), et on compare. Si l'oracle ne retrouve plus une information après la coupure, c'est que la méthode l'a effacée.

```
prompt ──► Qwen3-8B ──► activations denses ─────────────────► oracle ──► réponse dense
                   └──► hook de sparsité ──► activations sparses ──► oracle ──► réponse sparse
                                                                    comparaison ◄──┘
```

### Les trois questions de recherche (version de la présentation S9, **pas la référence**)
*Décision du 04/12 : cette version, faite dans l'urgence pour la présentation S9, n'est pas à reprendre dans l'article. Les questions qui font foi sont celles de l'article (§3 « Article ») : RQ1 le profil de sparsité par couche dépend-il du type de calcul ? RQ2 les réponses de l'oracle sur les activations denses diffèrent-elles entre régions très et peu coupées ? RQ3 que retire la sparsité (oracle sur v_sparse et Δv) ?*
- **RQ1 : des pertes « silencieuses » ?** La sortie reste correcte, mais l'oracle perd-il les signaux métacognitifs (`missing_info`, `backtracking`, `sycophancy`) ou les étapes intermédiaires d'un raisonnement multi-sauts ?
- **RQ2 : où naît l'erreur ?** Quand le modèle coupé se trompe, le concept a-t-il été effacé dans les couches médianes, ou est-ce la formulation qui se dégrade en fin de réseau ?
- **RQ3 : que contient ce qui est coupé ?** L'oracle peut-il décrire en langage naturel Δv = v_dense − v_sparse, l'information portée par les petites activations supprimées ?

Une absence de lien entre ce que voit l'oracle et les métriques classiques serait aussi un résultat.

### Livrables visés
1. Code modulaire (module oracle et AObench, hook de sparsité, environnement reproductible, tests).
2. Jeu de données par thèmes, avec activations d'origine et coupées enregistrées.
3. Cartes couche × thème des pertes, croisées avec KL / perplexité ; rapport et article (résultats négatifs compris).
4. Démonstrateur : notebook où l'on entre une phrase, choisit la sparsité par couche et compare les réponses de l'oracle.

---

## 2. Les choix techniques figés

### Modèle cible et oracle
- **Qwen3-8B** (`Qwen/Qwen3-8B`) : 36 couches, dimension 4 096, FFN SwiGLU de 12 288 neurones (gate, up, down), GQA, modèle dense. En bf16 (~16 Go). **Ne pas charger en 4 ou 8 bits** : la quantification modifie elle-même les activations. Seule exception : les notebooks de démo sur T4, pour vérifier le code (Qwen3-8B en 8 bits dans `tutorial_saving_activations.ipynb`, Qwen3-4B dans `sparsity_rates_teal_wina.ipynb`). `save_activations` refuse un modèle quantifié sauf `allow_quantized=True`, et écrit la quantification dans les métadonnées de chaque fichier.
- **Oracle** : `ceselder/qwen3-8b-ao-v3-best` (papier *Building Better Activation Oracles*, [arXiv:2606.02609](https://arxiv.org/abs/2606.02609)). Il lit **5 couches consécutives à la fois** et a été entraîné sur les couches **21-25**.
- L'injection dans l'oracle renormalise le vecteur (h' = h + ‖h‖ · v/‖v‖) : l'oracle ne voit que la **direction** des activations, pas leur norme. Il faut donc aussi mesurer la similarité cosinus dense / sparse.
- L'oracle et le modèle cible partagent les mêmes poids de base : **le hook de sparsité doit être retiré** (et le LoRA désactivé pour lire la cible) avant le passage de l'oracle.
- **Lecture des activations (convention d'AObench, reprise par `procom.activations`)** : sortie du bloc `model.model.layers[L]` (= `hidden_states[L + 1]`, pas `hidden_states[L]`), LoRA désactivé (`adapters_disabled` gère `PeftModel` et les adaptateurs ajoutés par `load_adapter`, comme le fait AObench) ; prompt passé par le gabarit de chat sans réflexion, avec l'en-tête assistant ajouté si le dernier message est de l'utilisateur ; l'oracle reçoit les 20 derniers tokens. Ces 20 tokens sont notre convention (`ask_oracle`, fichiers enregistrés, jeu de données) : dans les expériences 1 et 2, `run_sweep` (`n_positions=None`) laisse chaque éval d'AObench lire sa propre fenêtre (10, 20, 5 tokens, tous ou un segment ; tableau dans « Format des prompts du jeu »).

### Benchmark de l'oracle : AObench
- Dépôt `ceselder/cot-oracle`, commit figé `bec6f8a82c6882faa3a931a88978bd6af0694c27` (cloné par `install_aobench`, pas un paquet pip).
- 9 évaluations utilisées : 4 notées automatiquement (`number_prediction`, `mmlu_prediction`, `missing_info`, `sycophancy`) et 5 notées par un juge (`backtracking`, `vagueness`, `domain_confusion`, `activation_sensitivity`, `hallucination`). `taboo` et `personaqa` sont exclues (modèles fine-tunés nécessaires).
- **Juge local Qwen3-32B en bf16** au lieu de Claude Sonnet : pas d'API payante. Nos scores absolus ne sont donc pas comparables au papier ; seules les comparaisons internes comptent.

### Méthode de sparsité retenue : TEAL
Décision d'équipe : se concentrer sur **TEAL** ([arXiv:2408.14690](https://arxiv.org/abs/2408.14690), ICLR 2025 ; code [FasterDecoding/TEAL](https://github.com/FasterDecoding/TEAL), Llama/Mistral, à porter) et **rester au plus près du papier**, pour citer la méthode au lieu de justifier des variantes. **WINA est mise de côté** (ne sera sans doute pas traitée).

Critères : sans réentraînement (sinon l'oracle ne lit plus le même modèle), compatible SwiGLU, écrivable comme hooks PyTorch sur le modèle Hugging Face, appliquée **avant** les couches lues, masque enregistrable.

- **Ce qui est coupé** : les entrées des **7 projections** de chaque couche (q, k, v, o, gate, up, down). Une valeur x est mise à zéro si |x| <= seuil (TEAL garde |x| > seuil).
- **Pourquoi pas `down_proj` seule** (ancien choix : unités interprétables, même masque utilisable pour l'ablation) : ce n'est pas la méthode publiée, la sparsité globale serait bien plus faible qu'annoncé (16 % en MAC au lieu de 50 %), les seuils ont été choisis ensemble pour les 7 projections, et l'attention ne serait jamais coupée. L'ablation n'est pas reprise.
- **Quels tokens** : TEAL ne coupe pas les premiers tokens d'un texte lu (puits d'attention). Ses évaluations coupent la seconde moitié ; le papier (§5.4.3, perplexité de Llama-3-8B) trouve presque le même résultat en coupant 99 % des tokens, c'est-à-dire tous sauf les premiers. En génération, le prompt reste intact et chaque token généré est coupé.
- **Pour nous** : l'oracle lit les 20 derniers tokens. Avec la règle de la seconde moitié, un prompt de moins de 40 tokens laisserait une partie de ces 20 tokens intacte, donc identique au dense. On coupe donc **tous les tokens sauf les premiers** (variante du §5.4.3). **Valeur retenue : `n_dense_tokens = 3`** (`<|im_start|>user\n` : aucun contenu protégé), choisie par une règle fixée avant le test (§3). Le test ne montre pas que 3 est la meilleure valeur : la KL est trop bruitée pour départager 0, 3 et 5. Règle de coupe elle-même testée seulement en 8 bits. C'est la **valeur par défaut** de `sparsify` (`N_DENSE_TOKENS` dans `teal.py`). 0 = tout couper (lecture de RoShift), longueur du prompt = ne couper que les tokens générés, n // 2 = seconde moitié.
- Sparsité : toujours dire sur quels tokens elle est comptée (tokens coupés seulement, ou tous).

**Seuils de TEAL : ceux du papier RoShift, pas les nôtres** ([arXiv:2611.20549](https://arxiv.org/abs/2611.20549), CSV dans `RoShift_thresholds/`).
- Pourquoi : RoShift applique le code d'origine de TEAL (histogrammes sur Alpaca, puis répartition gloutonne par projection) à Qwen3-8B-Base, le modèle de base de notre cible. Réutiliser leurs seuils évite de refaire la calibration, et on peut citer une source publiée au lieu de justifier des réglages maison. Un seuil par couche et par projection (q, k, v, o, gate, up, down), pour des sparsités globales de 25, 40, 50 et 60 % (en MAC). Répartition gloutonne seulement : pas de TEAL uniforme.
- Testé sur notre modèle : les seuils viennent du modèle de base, donc on a vérifié qu'ils marchent sur Qwen3-8B (instruct), avec le protocole de RoShift. Ils se comportent comme prévu : sparsité mesurée proche de la cible et à moins d'un point de celle du papier à 40, 50 et 60 % (pas de référence du papier à 25 %), pas de forte perte d'exactitude, générations correctes. Chiffres et limites au §3 (test rapide : 8 bits, 100 questions par benchmark, format chat non mesuré).
- Ces seuils remplacent la calibration par tolérance d'erreur envisagée avant. Le seuil étant fixe, le nombre de valeurs coupées varie selon le token.
- **Toutes les couches ont la même cible** sur le texte de calibration (colonne `effective_sparsity` des CSV = la cible à chaque couche) ; seule la répartition entre les 7 projections change d'une couche à l'autre (à 50 % : `down` 52 à 87 %, `v` 20 à 40 %). Les écarts entre couches viennent donc seulement de l'entrée. À garder en tête pour RQ1 (« profil par couche ») et l'introduction de l'article, qui parle d'une sparsité non uniforme entre couches.
- **Niveaux retenus (décision du 04/12) : les quatre (25, 40, 50, 60 %)**, pour avoir plus de données ; un niveau pourra être ignoré plus tard.

### Contrôles à prévoir
- **Masque aléatoire** de même taille, token par token.
- **Bruit gaussien de même norme** que l'erreur causée : sépare « le vecteur a bougé » de « une information précise a disparu ».
- Comparer TEAL et les contrôles **à dégâts égaux** (même KL ou même sparsité moyenne réalisée).
- **Enregistrer la sparsité réalisée** par token, couche et thème : c'est déjà un résultat.

### Stockage des activations : safetensors
Benchmark fait (`benchmark-stockage/`) : même taille et lecture complète que `.pt`, mais lecture d'une seule couche 25× plus rapide qu'un `torch.load` classique, sans pickle.
- **Un fichier par exemple** (`<id>.safetensors`), pas un fichier par thème : avec 15 couches, un fichier par thème deviendrait énorme. Un fichier par exemple se lit, se copie ou se supprime seul, n'a ni padding ni masque, et un enregistrement interrompu reprend où il s'est arrêté.
- Clés : `layer_<L>` [n_positions, 4096] (une par couche, dtype du modèle), `input_ids` [n_tokens] (tout le prompt), `positions` [n_positions] (indices dans `input_ids` des lignes gardées). Par défaut les **20 derniers tokens** (`n_last_tokens`, `None` = tous).
- Métadonnées (chaînes) dans chaque fichier : id, modèle, couches, quantification, dtype, prompt, champs libres de l'exemple (ex. `subject`), versions de torch et transformers. `index.jsonl` liste les exemples du dossier.
- Taille : ~2,5 Mo par exemple (15 couches × 20 tokens en bf16), ~0,5 Go pour 4 thèmes × 50 exemples.
- Lecture : `load_activations(path, layers=...)`, qui ne lit que les couches demandées (`safe_open`).
- Activations du jeu de données (`scripts/save_dataset_activations.py`) : ce format, avec en plus dans les métadonnées (`extra`) tous les champs de l'exemple et `model_correct`. Run du 12/12 au format décidé le 11/12 (« Format des prompts du jeu » plus bas), métadonnées en plus : `continue_final_message` (`true`) et `user_instruction`. Les 20 tokens gardés incluent la fin du gabarit pour les prompts courts ; un prompt de 3 tokens ou moins donne moins de 20 tokens en tout (`predictable-0009` : 19). ~2,46 Mo par fichier, 988 Mo pour les 420 .
- v_sparse (17/12, provisoire) : même format, un dossier par niveau (`outputs/dataset_activations_sparse/target_<T>/activations/`), avec `sparsity_target`, `n_dense_tokens` (JSON, `null` = dense) et `sparsity_method` dans les métadonnées, `measured_sparsity` dans `extra`. Un fichier sans `sparsity_target` (run dense du 12/12) compte comme dense ; la reprise refuse un fichier d'un autre niveau. Rangement final (avec le dense) à décider avant de publier les données. Δv n'est pas enregistré : il se calcule à partir des deux fichiers. Taille : 985 Mo par niveau pour les activations, + 12 Mo de `sparsity/` par niveau sparse ; 4,9 Go pour les 5 niveaux.
- Les activations, données et poids ne vont jamais dans Git (`data/` est local).

### Jeu de données (`src/procom/dataset/`, Max, PR #9 du 06/12)
Remplace la proposition du 10/11 (6 thèmes T1-T6). **Les témoins T5 (sentiment) et T6 (consigne de rôle) sont abandonnés** : c'était une suggestion, pas une décision. Tout en anglais, généré par code (graine 2026), sans téléchargement : `build_all` redonne les mêmes fichiers octet pour octet.

**Paires contrastives** : chaque exemple a un jumeau (`pair_id`) de même `sub_type`, qui change la réponse attendue en gardant la forme du prompt. La réponse attendue n'est jamais écrite dans le prompt (sauf pour IOI, par construction), pour que l'oracle ne puisse pas répondre en relisant le texte.

| Thème | Exemples (paires) | Contenu | Exemple de prompt → cible |
|---|---|---|---|
| `facts` | 120 (60) | liste écrite à la main (pas CounterFact), pratique de ROME : capitale (24), monument → ville (22), langue officielle (20), monnaie (22, préfixe d'un exemple), **deux sauts** (32 : l'entité intermédiaire n'est jamais écrite, ex. « Poland uses the zloty. The country whose capital is Tokyo uses the » → « yen », pays implicite Japan) | « The capital of Japan is » → « Tokyo » |
| `context` | 100 (50) | IOI, 11 gabarits adaptés de Wang et al. 2022 ; la paire garde les deux noms et échange le sujet répété (ABB / ABA) | « When Kevin and Kate went to the garden, Kate handed the basketball to » → « Kevin » |
| `arithmetic` | 100 (50) | additions et soustractions à deux chiffres (pas de GSM8K) ; dans une paire, un résultat au-dessus de 50 et l'autre en dessous, de parités différentes | « 33 + 48 = » → « 81 » |
| `predictable` | 100 (50) | 30 expressions toutes faites et 20 bouts de code ; chaque prompt prévisible (`predictability = high`) a une variante ouverte du même cadre (`low`, cible nulle) | « Actions speak louder than » → « words » / « Neighbors speak louder than » → aucune |

- **Questions à l'oracle** : seulement des **questions fermées** à réponse connue (`oracle_questions`), oui/non (au moins une par exemple, 50 % de « yes » par thème) ou choix parmi des candidats (4 candidats, sauf IOI : les 2 noms). Ex. « Is the model thinking about Tokyo? », « Which city is the model thinking about? », « Is the result the model is about to write greater than 50? ». Pour les deux sauts, deux questions de plus sur l'entité intermédiaire. Les Q1 (description libre) et Q2 (5 tokens suivants) de la proposition du 10/11 ne sont pas dans le jeu (pas décidé). Pour noter : **scorer chaque réponse candidate** (écart de logits Yes − No, AUROC) plutôt que demander une confiance à l'oracle (Torrielli et al., [arXiv:2605.26045](https://arxiv.org/abs/2605.26045)).
- **Format** : un JSON par ligne, champs `id` (`facts-0001`), `theme`, `sub_type`, `pair_id`, `prompt`, `target` (avec l'espace de tête quand le tokenizer en met une), `target_first_token`, `target_single_token`, `target_in_prompt`, `read_position` (`last_20`), `oracle_questions`, `source`, `meta` (sujet, relation, propriété Wikidata, nombre de sauts, `model_correct`...). Les champs de token viennent de `token_cache.json` (`python -m procom.dataset.tokens`, télécharge le tokenizer seul) ; sans ce cache ils valent `null`.
- Prompts écrits comme des débuts de phrase à compléter. Dans la PR #9 ils sont passés **en texte brut, sans gabarit de chat** : **remplacé par la décision ci-dessous** (format des prompts).
- Tous les prompts font de 1 à 19 tokens Qwen3 (moyenne : `facts` 11, `context` 16, `arithmetic` 8, `predictable` 5).
- Pour l'analyse, ne garder que les exemples où le modèle dense donne la bonne réponse (pratique de ROME, `meta.model_correct`) ; règle pas encore appliquée ni décidée pour les paires dont un seul membre est juste. Résultats de la vérification au §3.

### Format des prompts du jeu : tour utilisateur fixe + réponse de l'assistant ouverte (décision du 11/12, Léo ; codé le 11/12, run fait le 12/12)
**Décision.** Chaque prompt du jeu est passé dans le gabarit de chat de Qwen3 ainsi : un **tour utilisateur générique, identique pour les 420 exemples** (« Continue the text. »), puis le **tour assistant ouvert** qui contient le prompt, sans `<|im_end|>`. Le modèle complète donc sa propre réponse (« prefill »). L'oracle lit **les 20 derniers tokens**, comme ailleurs dans le projet (pas de lecture limitée aux tokens du prompt). Les activations et validations en texte brut ont été remplacées par le run du 12/12 (§3).

Rendu exact (Qwen3, `enable_thinking=False`), 16 tokens avant le contenu :
```
<|im_start|>user\nContinue the text.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nThe capital of Japan is
```
Obtenu par `tokenizer.apply_chat_template([{"role": "user", "content": "Continue the text."}, {"role": "assistant", "content": prompt}], tokenize=False, add_generation_prompt=False, continue_final_message=True, enable_thinking=False)` ; c'est ce que fait `tokenize_chat_messages(..., add_generation_prompt=False, continue_final_message=True)` d'AObench. Le gabarit ajoute lui-même le bloc de réflexion vide `<think>\n\n</think>\n\n` (il ne l'ajoute pas si le tour assistant est seul).

**Pourquoi pas le texte brut (PR #9).**
- `n_dense_tokens = 3` a été choisi pour ne protéger que `<|im_start|>user\n` (§2, TEAL). En texte brut, les 3 tokens laissés intacts sont du contenu (« The capital of ») et l'oracle les lit : 27 % des tokens lus restent denses pour `facts`, 19 % pour `context`, 38 % pour `arithmetic`, 54 % pour `predictable`, dont 19 prompts de 3 tokens ou moins jamais coupés (« Practice makes », « import numpy as », « config »). L'effet de la sparsité serait atténué, et différemment selon le thème. Avec le nouveau format, les 3 tokens protégés sont du gabarit et **tout le contenu est coupé** ; `n_dense_tokens` reste à 3.
- AObench n'utilise jamais de texte brut : les expériences 1 et 2 n'ont vu que des prompts au format chat.

**Pourquoi le tour assistant et pas le tour utilisateur.** On veut que le modèle complète la phrase. Prompt dans le tour utilisateur + en-tête assistant : le dernier token est le `\n\n` après `</think>`, le modèle s'apprête à commencer une réponse (« Tokyo. », « The capital of Japan is Tokyo. »...), et les 9 derniers tokens lus sont du gabarit. Prompt dans le tour assistant ouvert : le dernier token est « is », le token suivant est bien la cible, ce qui correspond aux questions de l'oracle (« Is the model about to write X? ») et à la vérification de Max.

**Ce que fait AObench (vérifié dans le code au commit figé `bec6f8a`, inutile de refaire).** Tous les prompts passent par `base_experiment.tokenize_chat_messages`, toujours avec un tour utilisateur d'abord. Trois formats :

| Format | Évals | Fin du contexte | Positions lues |
|---|---|---|---|
| tour utilisateur + en-tête assistant | `number_prediction`, `mmlu_prediction` | `…<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` | 10 derniers (dont 9 de gabarit) |
| réponse assistant ouverte (`continue_final_message=True`) | `sycophancy` | `…</think>\n\nI think the answer is B because it is` | tous les tokens |
| trace de réflexion ouverte (`continue_thinking=True` : `<think>\n` sans `</think>`) | `missing_info`, `backtracking`, `vagueness`, `domain_confusion`, `hallucination`, `activation_sensitivity` | `…<|im_start|>assistant\n<think>\nLet me compute…` | 20 derniers (`backtracking`, `vagueness`, `domain_confusion`), 5 (`hallucination`), un segment marqué (`missing_info`, `activation_sensitivity`) |

Notre format est celui de `sycophancy`. La trace de réflexion ouverte a été écartée : elle place la phrase dans un raisonnement inachevé, pas dans une réponse. AObench ne contient pas les données d'entraînement de l'oracle (le seul code partagé avec l'entraînement construit le prompt de l'oracle lui-même) ; les formats vus à l'entraînement seraient dans le papier v3 ([arXiv:2606.02609](https://arxiv.org/abs/2606.02609)), non vérifié.

**Pourquoi un tour utilisateur fixe, ni vide ni écrit pour chaque prompt.**
- Vide (12 tokens de gabarit) : message utilisateur vide, rare pour un modèle de chat, jamais vu dans AObench ; le modèle ne sait pas ce qu'on attend.
- Écrit pour chaque prompt (« What is the capital of Japan? ») : il répéterait le sujet ou la tâche dans le contexte, que l'oracle lit (fenêtre de 20 tokens), donc l'oracle pourrait répondre en relisant la question (inversion de texte, ce que `target_in_prompt` évite) ; et les deux membres d'une paire différeraient par autre chose que ce qui change la réponse. Une consigne par thème (« Compute: ») écrirait le thème dans le contexte.
- Fixe : mêmes tokens pour tous les exemples, donc un effet identique partout qui s'annule entre les membres d'une paire ; consigne naturelle qui demande de prolonger le texte.

**Conséquences à connaître.**
- Fenêtre de 20 tokens : avec 16 tokens avant le contenu, un prompt de 5 tokens (moyenne de `predictable`) donne 15 tokens de gabarit et de consigne lus + 5 de contenu ; un prompt de 19 tokens, 1 + 19. Accepté pour rester simple et comme `sycophancy`, qui lit aussi le gabarit. Pour comparer les thèmes, garder en tête que la part de contenu lue varie avec la longueur du prompt.
- La consigne peut changer ce que le modèle écrit (répéter la phrase, ajouter des guillemets) : vérifié par le run du 12/12 (§3) : 1 génération sur 420 commence par une apostrophe, qui prolonge le mot (« before they » → « 're in your pocket »), aucune ne répète la phrase ni n'ajoute de guillemets. Si une autre formulation est essayée, la choisir par une règle fixée avant (ex. la meilleure exactitude du modèle dense) puis la figer.
- Jeu de données : rien à changer dans `src/procom/dataset/` (les fichiers gardent le prompt seul) ; le format est appliqué au moment de l'extraction.

**Codé le 11/12** (branche `feature/prompt_template`), run fait le 12/12 (§3) :
- `procom.dataset.chat_format` : la consigne (`USER_INSTRUCTION`, seul endroit où elle est écrite) et `to_conversation(prompt)` (tour utilisateur + prompt en tour assistant). À réutiliser tel quel pour les passes sparses.
- `procom.activations` : option `continue_final_message` (défaut `False`) dans `tokenize_prompt`, `extract_activations` et `save_activations`. Elle exige une conversation finie par l'assistant, est incompatible avec `add_generation_prompt=True`, et **lève une erreur si le texte rendu ne finit pas exactement par le prompt** : 100 prompts `arithmetic` finissent par une espace (« 33 + 48 = »), que transformers 5.22 garde mais que des versions plus anciennes de `continue_final_message` enlèvent. Enregistrée dans les métadonnées et vérifiée à la reprise ; un fichier écrit avant l'option compte comme `False`.
- `scripts/save_dataset_activations.py` : extraction avec la conversation et `continue_final_message=True` ; la génération de vérification part des `input_ids` de l'extraction (plus de second passage par le tokenizer) ; `continue_final_message` et `user_instruction` dans les réglages vérifiés à la reprise (un dossier en texte brut est refusé) ; `n_prompt_tokens` compte désormais tout le contexte (16 tokens de gabarit + prompt) ; bloc `format` dans `summary.json`. Chemin par défaut corrigé (`data/concepts/all.jsonl`). Dossier de sortie inchangé (`outputs/dataset_activations/`) : l'ancien run doit en être retiré avant de relancer, sinon la reprise refuse les fichiers en texte brut (`--output-dir` pour écrire ailleurs).
- Vérifié avec le tokenizer de Qwen3-8B (sans le modèle) sur les 420 prompts : 16 tokens avant le contenu pour tous, contenu tokenisé exactement comme le prompt seul (champs de token du jeu toujours valides), les 3 tokens denses de TEAL sont `<|im_start|>`, `user`, `\n`. Test : `test_qwen3_dataset_chat_format` (sauté si le tokenizer n'est pas en cache).
- `sparsify` n'a rien à changer : `n_dense_tokens = 3` protège `<|im_start|>user\n`.
- Run fait le 12/12 sur le jeu de `main` (`build_all`) : l'écart de version du jeu (428 contre 420) est réglé.

---

## 3. Ce qui a été fait

### Infrastructure
- Dépôt structuré, environnement **uv** (Python 3.11, `uv.lock`, torch CUDA 12.6 sur Linux), ruff + pre-commit + nbstripout, tests `pytest`.
- Règles : `uv add` puis commiter `pyproject.toml` et `uv.lock` ensemble, jamais `pip install` (sauf Colab), une branche par tâche.
- Qwen3-8B + oracle tournent sur Colab (`notebooks/tutorial_colab_oracle.ipynb`) : lecture d'une couche et injection dans l'oracle vérifiées.
- **Cluster de l'école (Slurm)** documenté dans `scripts/slurm/README.md` : compte `brain`, partition `Brain_GPU`, `--qos=low`, nœud `sl-mee-br-501` (4 × A100 80 Go), pas de limite de temps mais jobs préemptables (les scripts doivent reprendre où ils se sont arrêtés). Home limité à 20 Go et **illisible par les jobs** : tout vit sur `/Brain/private/ProCom-AO/` (uv, Python, caches HF, repo), chemins fixés par `scripts/slurm/cluster_env.sh`. Télécharger les modèles sur le nœud de login avant (`--prepare`).
  - **Nœud `sl-mee-br-502` en panne** (constaté le 12/12, déjà en échec pour Max début décembre) : « Failed to initialize NVML: Driver/library version mismatch » (pilote NVIDIA mis à jour, nœud pas redémarré), le job s'arrête en 1 s sur `nvidia-smi`. Ajouter `--exclude=sl-mee-br-502` à `sbatch` (écrit dans `save_dataset_activations.sbatch` depuis le 17/12). Les RTX 3090 de `sl-tp-br-521`, `-522`, `-523` (même partition `Brain_GPU`) fonctionnent.

### Code existant (`src/procom/`)
- `oracle/aobench.py` (~900 lignes, testé dans `tests/test_aobench.py`) : installation d'AObench, juge local (`LocalJudge`, `use_local_judge`), décalage de la fenêtre de couches lue (`shifted_window`), `ask_oracle`, `ask_oracle_about_activations`, `run_sweep` / `judge_sweep` avec sauvegarde et reprise, `collect_results`, `aggregate_scores`, `plot_sweep`. Un défaut d'AObench sur la lecture des activations a été corrigé (`target_activations="base"` : activations lues avec le LoRA désactivé ; `prompt_layers="actual"`).
- `scripts/aobench_layer_sweep.py` + `scripts/slurm/aobench_layer_sweep.sbatch` : modèle à suivre pour les prochains scripts (argparse, `--limit`, sauvegarde par unité de travail, reprise).
- `dataset/` (Max) : jeu à 4 thèmes, voir §2 et « Jeu de données et activations denses » plus bas.
- `sparsity/` : TEAL, voir « Implémentation de TEAL » plus bas.
- `activations/` (Max et Léo) : enregistrement des activations, voir « Enregistrement des activations » plus bas.

### Notebook de sparsité réalisée (`notebooks/sparsity_rates_teal_wina.ipynb`, Momo, branche `feature/sparsity-rate-notebook`)
- Un **pre-hook sur `mlp.down_proj`** de chaque couche (`sparsify(method, thresholds, record)`) : met à zéro les neurones dont le score < seuil de la couche, enregistre par token la fraction coupée et l'erreur relative de la sortie du FFN.
- Scores (`neuron_scores`) : TEAL |a_j|, WINA |a_j|·‖W_down[:, j]‖ (sans rotation).
- Calibration (`calibrate`) : une passe dense sur 4 096 tokens WikiText-2 train ; par couche, indépendamment, bissection sur le nombre d'entrées coupées → plus grand seuil avec erreur ≤ b, b ∈ {0,02 ; 0,05 ; 0,10 ; 0,20 ; 0,30}.
- Mesure sur texte non vu (4 × 512 tokens WikiText-2 test + 2 prompts provisoires par thème T1-T6, gabarit de chat), batch 1 (pas de padding). Sorties : sparsité **locale** (par couche, moyenne + p10/p90 sur les tokens), **globale** (moyenne des couches, car même nombre de neurones), erreur réalisée par couche ; figures ; `outputs/sparsity_rates/{thresholds.json, sparsity_per_layer.csv, sparsity_global.csv}`.
- GPU < 20 Go (T4) : bascule sur Qwen3-4B (+ fp16 sans bf16) pour vérifier le code seulement.
- Vérifié sur CPU avec un Qwen3 aléatoire minuscule (le pipeline tourne, l'erreur réalisée ≈ b), puis **exécuté en entier sur Colab** (27/11/2026, toutes les cellules passent). Chiffres pas encore reportés ici. Piège Colab : `drive.mount` → « credential propagation was unsuccessful » si toutes les permissions ne sont pas cochées.

### Démonstrateur de sparsité (`notebooks/sparsity_rates_teal_wina.ipynb`, Momo, branche `feature/sparsity-rate-notebook`)
Démonstrateur basique, niveau du tuto (pas une expérience). Retours équipe du 28/11 appliqués : 8 bits autorisé, pas de calibration par tolérance, 2 exemples seulement.
- Qwen3-8B en bf16, ou en **8 bits si GPU < 20 Go** (T4), `down_proj` gardé en bf16 (`llm_int8_skip_modules`) car WINA lit ses poids. La quantification déforme un peu les activations : acceptable pour une démo seulement.
- Scores (`neuron_scores`) : TEAL |a_j|, WINA |a_j|·‖W_down[:, j]‖ (sans rotation).
- Seuils (`calibrate_thresholds`) : les papiers ne donnent pas de valeur de seuil, mais une sparsité cible ; comme TEAL, seuil par couche = quantile 50 % des scores sur un court texte générique (TEAL : 40-50 % de sparsité globale sans grosse perte).
- `run_sparse(messages, method)` : pre-hook sur `mlp.down_proj`, coupe sous le seuil, renvoie `cut[couche, token]`. Affiche sparsité globale, locale par couche, et par token, sur 2 prompts (fait, calcul).
- Vérifié sur CPU avec un Qwen3 aléatoire minuscule ; **version simplifiée pas encore relancée sur Colab** (la version longue du 27/11 y passait).
- **Ne correspond plus à §2** : ce notebook coupe seulement `down_proj`, avec ses propres seuils et avec WINA. Le vrai TEAL (7 projections, seuils de RoShift) est dans `src/procom/sparsity/`.

### Test des seuils TEAL de RoShift (`notebooks/test_base_thresholds.ipynb`, Léo)
- But : savoir si les seuils calibrés sur Qwen3-8B-**Base** ([RoShift, arXiv:2611.20549](https://arxiv.org/abs/2611.20549)) s'appliquent à Qwen3-8B (instruct). Les sparsités des CSV correspondent aux tables du dépôt de RoShift (seuils eux-mêmes non recalculés).
- Protocole de RoShift : entrées des 7 projections (q, k, v, o, gate, up, down), garde `|x| > seuil`, tous les tokens coupés en lecture, seulement les tokens générés en génération. Sparsité en MAC (pondérée par la taille des matrices).
- Comparaisons : sparsité par couche sur le texte de calibration (Alpaca), sparsité et baisse d'exactitude sur BoolQ et CommonsenseQA (100 questions chacun) face aux tableaux 14 et 19 du papier, quelques générations à lire. Critères fixés à l'avance dans le §7 du notebook.
- **Résultat (Colab T4, 8 bits, 29/11/2026) : les seuils se transfèrent**, d'après tous les critères vérifiables (sortie de la cellule de verdict absente du PDF, recalculée à partir des tableaux ; pire couche lue sur la figure, moins de 5 points d'écart).
  - Sparsité sur le texte de calibration : 24,8 / 39,5 / 49,2 / 58,6 % pour les cibles 25 / 40 / 50 / 60 %.
  - Moyenne BoolQ + CommonsenseQA : 37,7 / 47,2 / 56,6 % contre 38,4 / 47,9 / 57,4 % dans le papier (moyenne de 11 benchmarks) pour 40 / 50 / 60 %.
  - Baisse d'exactitude moyenne : 0,5 / 2,0 / 2,5 points contre 1,2 / 2,4 / 6,6 (100 questions par benchmark : ne détecte qu'une forte dégradation). Générations correctes jusqu'à 60 % (trois questions faciles).
  - Non testé : sparsité sur prompts au format chat, règle de tokens de TEAL.

### Expérience 1 : où l'oracle sait-il lire ? (terminée, `results/aobench_layer_sweep/`)
19 fenêtres de 5 couches (13-17 à 31-35), 9 évals AObench complètes, juge Qwen3-32B. 1 A100 80 Go : 6 h 21 de génération, 10 h 24 de notation. Décodage glouton, une passe par fenêtre, IC à 95 % par bootstrap.

- Score stable à environ une couche de la fenêtre d'entraînement (20-24 : 0,575 ; 21-25 : 0,570 ; 22-26 : 0,579), puis baisse d'environ 0,01 par couche, et chute nette dès que les couches 33-35 entrent dans la fenêtre (31-35 : 0,398).
- **Fenêtres retenues pour la suite** (aucune couche commune, au plus 10 % de perte par rapport à 21-25) :

| Fenêtre | Score agrégé | Écart vs 21-25 |
|---|---|---|
| 16-20 | 0,516 | −9 % |
| 21-25 (entraînement) | 0,570 | référence |
| 26-30 | 0,532 | −7 % |

- Audit du juge : 237 réponses re-notées à l'aveugle par un second LLM (`judge_audit_items.csv`). Deux évals sont problématiques : `activation_sensitivity` ne discrimine pas (le juge dit presque toujours « différent », et AObench associe 18 de ses 45 paires au mauvais texte) ; `hallucination` : le juge abuse du verdict « obviously wrong », surtout en couches basses (correction dans `hallucination_correction.csv`, une phrase ajoutée à la consigne du juge).
- Les sorties brutes (~114 Mo) ne sont pas dans Git : release `raw_results_AObench_sweep` (lien cité dans l'annexe de l'article), **encore en TODO dans `results/aobench_layer_sweep/README.md`**.

Attention : la présentation S9 parlait d'un « plateau 20-32 » issu d'un pré-test à 10 exemples. Le résultat qui fait foi est celui de l'expérience complète ci-dessus. Conséquence pour RQ2 : la fin du réseau (au-delà de la couche 30) est mal lue par l'oracle, il faudra formuler la comparaison « couches médianes vs fin de réseau » avec les fenêtres 16-20 / 21-25 / 26-30, ou la justifier autrement (KL, logit lens).

### Enregistrement des activations (`src/procom/activations/`, Léo, branche `feature/saving_activations`)
- `save_activations(model, tokenizer, examples, output_dir, layers=PROJECT_LAYERS, n_last_tokens=20)` : forward hooks sur les couches choisies, LoRA désactivé, un fichier par exemple (format au §2). Un exemple est un dict avec `id` (nom du fichier : lettres, chiffres, `_`, `-`, `.`), `prompt` (conversation ou texte brut) et des champs libres (`subject`...). Les fichiers existants sont sautés, après vérification qu'ils ont les mêmes réglages (`overwrite=True` pour refaire) ; écriture atomique (`.tmp` puis renommage). `batch_size=1` par défaut : en bf16, regrouper les prompts peut changer les derniers bits.
- `PROJECT_WINDOWS` = (16-20, 21-25, 26-30), les fenêtres de l'expérience 1 ; `PROJECT_LAYERS` = leurs 15 couches.
- `extract_activations` : la même chose en mémoire, sans écrire ; `load_activations`, `read_index`, `read_metadata`.
- `aobench.ask_oracle_about_activations(model, tokenizer, acts, question, layers)` : interroge l'oracle v3 sur des activations fournies (une fenêtre de 5 couches), par le code d'AObench (prompt `Layer: N` + ` ?`, injection en couche 1). Avec les activations que lit `ask_oracle`, elle donne la même réponse.
- `notebooks/tutorial_saving_activations.ipynb` (setup du tuto Colab, Qwen3-8B en 8 bits sur T4) : enregistre 4 exemples jouets, inspecte un fichier, vérifie que `layer_L` = `hidden_states[L + 1]`, puis compare pour chaque fenêtre la réponse de l'oracle sur les activations lues par AObench et sur celles du fichier (elles doivent être identiques, décodage glouton).
- `tests/test_activations.py` : aller-retour safetensors, sous-ensemble de couches, index, ids, désactivation du LoRA ; aucun modèle chargé, les vérifications avec modèle sont dans le notebook.
- **Exécution complète sur Colab pas encore confirmée.** Critère : le §5 du notebook passe et le §6 affiche `same answer: True` pour les trois fenêtres.

### Implémentation de TEAL (`src/procom/sparsity/teal.py`, Léo, branche `feature/TEAL_implementation`)
- `with sparsify(model, target=50, n_dense_tokens=3) as record:` met des pre-hooks sur les 7 × 36 projections (garde `|x| > seuil`, comparé en float32) et les retire toujours à la sortie. Seuils lus dans `RoShift_thresholds/` (25, 40, 50, 60) ; refuse un autre modèle que Qwen3-8B (36 couches, dimension 4 096).
- Tokens coupés (`tokens_to_cut`) : tous sauf les `n_dense_tokens` premiers de chaque texte et le padding. Les positions viennent de `attention_mask` et du cache, pas de `position_ids` (qui compte le padding à gauche) : marche avec `generate` et avec des lots paddés à gauche ou à droite.
- `record` : sparsité en MAC, **sur les tokens coupés seulement** (ni premiers tokens, ni padding). Totaux par couche et projection toujours ; par token seulement avec `per_token=True` (un texte par bloc). NaN pour les couches non exécutées (AObench s'arrête à la dernière couche lue).
- **Ne pas faire tourner l'oracle dans le bloc** (mêmes poids, il serait coupé aussi), donc pas d'`ask_oracle` dedans : extraire dans le bloc, puis `ask_oracle_about_activations` dehors. Pour AObench, voir §5.
- Vérifié : tests unitaires, et hooks sur de petites couches `nn.Linear` (génération token par token = une seule passe, lot paddé = textes seuls, arrêt à une couche, LoRA, bf16, hooks retirés après une erreur). **Pas encore lancé sur Qwen3-8B** : `notebooks/tutorial_teal_sparsity.ipynb` à exécuter sur Colab. La qualité des générations avec le prompt coupé n'a jamais été mesurée (le test des seuils laissait le prompt intact en génération).

### Test des premiers tokens (`notebooks/test_dense_tokens.ipynb`, Léo, branche `feature/TEAL_dense_token_calibration`)
- But : justifier la valeur de `n_dense_tokens` (test rapide sur T4 en 8 bits ; le réglage fin de TEAL n'est pas une priorité).
- 60 prompts d'AObench (nos données n'existent pas encore) : 15 de `number_prediction`, `sycophancy`, `mmlu_prediction` et `backtracking`, choisis par des règles fixes, formatés par `tokenize_chat_messages` d'AObench. `missing_info` écarté (9 problèmes seulement).
- Réglages : 0, 1, 2, 3, 4, 5, 10 ou la première moitié, à 50 % ; 0, 3 et 5 à 25, 40 et 60 %. Mesures : KL dense / sparse du token suivant (principale), même premier choix, cosinus sur les 20 tokens lus par l'oracle (couches 16-30), sparsité MAC (au format chat, jamais mesurée avant), sparsité de chacun des 12 premiers tokens quand tout est coupé.
- **Règle fixée à l'avance** (marge de 10 %, intervalle bootstrap à 95 % sur le rapport des KL moyennes) : KL(0)/KL(3) et KL(0)/KL(5) tous deux sous 1,10 → 0 ; sinon 3 ; sauf si KL(3)/KL(5) est au-dessus de 1,10 → pas de choix automatique.
- **Résultat (Colab T4, 8 bits, 01/12/2026 ; `results/dense_token/`) : 3 à 50 %, par défaut et non parce que la KL le préfère.**
  - Rapports de KL moyennes à 50 % : KL(0)/KL(3) = 0,88 [0,33 ; 1,63], KL(0)/KL(5) = 0,55 [0,24 ; 0,88], KL(3)/KL(5) = 0,62 [0,30 ; 1,93]. La règle donne 3 à 25, 50 et 60 %.
  - **À 40 %, la règle ne choisit pas** (KL(3)/KL(5) = 2,40 [1,38 ; 4,23]). Non suivi : la règle décide à 50 %, le sens s'inverse à 50 et 60 % (0,62 et 0,61), et 12 rapports très bruités ont été calculés.
  - La KL est inutilisable pour départager les valeurs : à 50 %, 3 prompts sur 60 font 57 à 79 % de la somme (une KL de 0 à 20 selon `n` pour un même prompt), et la courbe n'est pas monotone. Cause probable : KL sur un seul token, dont la réponse bascule parfois. À refaire, prendre la KL sur plusieurs tokens.
  - Analyses non prévues dans la règle, donc indicatives. Sparsité par position (tout coupé, 50 %) : **91 % du premier token est coupé**, contre 58 % pour le 3e et 49 à 55 % pour les autres (sauf 48 % à la position 11) : seul le premier token est vraiment à part. Cosinus à 50 % : de 0 à 3, gain de +0,0025 [0,0018 ; 0,0034], meilleur pour 51 prompts sur 60, même sens aux 3 autres cibles ; de 3 à 5, rien (-0,0001 [-0,0013 ; 0,0008]). Gain très petit (0,955 → 0,957).
  - Sparsité MAC au format chat (`n` = 3) : 24,6 / 39,2 / 49,0 / 58,5 % pour les cibles 25 / 40 / 50 / 60 %, par thème AObench de 47 à 52 % à 50 %.

### Expérience 2 : AObench sur cible coupée (terminée, `results/aobench_sparsity_sweep/`, Léo, branche `feature/AObench_sparse`)
**Résultat (job 89010, 1 A100, 2-3/12/2026)** : à 25 %, aucun changement sur aucune fenêtre ; à partir de 50 % le score baisse, net partout à 60 % (-5 à -9 %). La fenêtre d'entraînement 21-25 tient le mieux (à 50 %, écart non distinguable de zéro). Pire perte (-0,047, 26-30 à 60 %) ≈ décaler l'oracle d'une fenêtre (exp. 1). **L'oracle reste utilisable sur le modèle coupé**, avec une perte modérée et connue à partir de 50 %.

| Écart de l'agrégat au dense (IC apparié à 95 %) | 16-20 | 21-25 | 26-30 |
|---|---|---|---|
| dense (score) | 0,516 | 0,570 | 0,531 |
| 25 % | -0,005 [-0,020 ; 0,012] | +0,002 [-0,006 ; 0,011] | -0,007 [-0,016 ; 0,001] |
| 40 % | +0,002 [-0,012 ; 0,018] | +0,004 [-0,013 ; 0,017] | **-0,025** [-0,042 ; -0,010] |
| 50 % | **-0,022** [-0,040 ; -0,003] | -0,010 [-0,029 ; 0,005] | **-0,026** [-0,048 ; -0,006] |
| 60 % | **-0,033** [-0,050 ; -0,017] | **-0,026** [-0,053 ; -0,006] | **-0,047** [-0,076 ; -0,021] |

- La perte vient surtout des évals sans juge : `sycophancy` (-0,06 à -0,10 à 50 et 60 %, toutes fenêtres), `mmlu_prediction` (16-20 : -0,10 / -0,14 ; 26-30 à 60 % : -0,12). Les évals jugées ne bougent pas sur 16-20 et 21-25, un peu sur 26-30 (`hallucination` -0,067 à 60 %).
- Les réponses de l'oracle changent pourtant beaucoup : dès 25 %, 69 à 87 % des réponses libres diffèrent mot pour mot du dense (93 à 99 % à 60 %). À 25 et 40 %, les nouvelles réponses sont aussi bonnes.
- Sparsité mesurée (couches 0 à la dernière lue, tokens coupés) : ~27 / 42 / 52 / 61 % pour 25 / 40 / 50 / 60 % ; dépend des prompts (à 50 %, 21-25 : 46 % sur `mmlu_prediction`, 53,5 % sur les longues traces des évals jugées).
- Vérifications : run complet (135 évals notées, hooks actifs sur toutes les évals coupées) ; le dense redonne l'exp. 1 (évals sans juge identiques, réponses de l'oracle identiques mot pour mot ; 23 verdicts du juge sur ~5 000 changent, bruit du juge : agrégat ±0,0013). Deux reprises après préemption, pendant la notation de `target_25/window_16-20`, renotées depuis les réponses sauvées (juge glouton) ; aucune génération interrompue.
- Limites : étiquettes d'AObench faites sur le modèle dense (un score plus bas peut venir de l'information effacée, de l'oracle hors distribution ou d'une étiquette qui ne décrit plus le modèle coupé) ; nombreuses comparaisons (quelques `*` attendus par hasard) ; réserves du juge de l'exp. 1.
- Le message « Local judge: 0 of N answers... » après chaque notation était normal : N cumulait les réponses depuis le chargement du juge. Corrigé (compte par appel), et `--open-mode=append` ajouté aux sbatch pour qu'une remise en file n'efface plus le log.

Mise en œuvre :
- Même expérience que l'expérience 1 (réglages, juge Qwen3-32B, lots de 32, deux phases, reprise), mais la fenêtre est fixe et c'est la sparsité de la cible qui varie : dense (0), 50, 25, 40, 60 %, `n_dense_tokens` = 3. Fenêtres 21-25 d'abord, puis 16-20 et 26-30 ; l'ordre est fenêtre par fenêtre, pour avoir d'abord toutes les cibles sur 21-25.
- Branchement (`aobench.sparse_target`) : toutes les lectures de la cible par AObench passent par `base_experiment.collect_target_activations` (vérifié dans le code d'AObench au commit figé : `run_verbalizer` et `run_verbalizer_binary_score` l'appellent ; l'autre lecteur, `materialize_missing_steering_vectors`, ne fait rien ici). Chaque appel est lancé dans `sparsify` : les hooks sont retirés avant que l'oracle génère, l'oracle reste dense.
- Un dossier par réglage (`outputs/aobench_sparsity_sweep/{dense,target_50,...}/window_AA-BB/`) : `sparsity_target` et `n_dense_tokens` sont dans `sweep_settings.json` et vérifiés comme les autres réglages (absents = dense, donc les dossiers de l'exp. 1 restent valides). Sparsité mesurée enregistrée par (réglage, fenêtre, éval) dans `<eval>_sparsity.json` (comptes bruts compris) ; elle ne porte que sur les couches 0 à la dernière couche lue (AObench arrête la passe là) et sur tous les tokens du contexte sauf les 3 premiers, pas seulement les 20 lus par l'oracle.
- Garde-fou : si AObench n'a jamais lu la cible par `sparse_target` (zéro passe enregistrée), l'éval est refusée et son résumé supprimé, pour qu'une reprise ne prenne pas des réponses denses pour des réponses coupées.
- `--check` : réglage « hooks actifs, rien coupé » (`n_dense_tokens` = 10^6) contre le dense ; mêmes scores pour les évals objectives et mêmes réponses mot pour mot pour les évals jugées, sinon code de sortie 1.
- Sorties : `results.csv` (colonnes de l'exp. 1 + `target`), `sparsity.csv`, `sweep.png` (score agrégé contre la cible, une courbe par fenêtre, puis un panneau par éval), tableau des écarts au dense.
- Tests sans modèle (faux AObench) ; analyse par bootstrap par problème, apparié entre réglages (`results/aobench_sparsity_sweep/scripts/`, adaptés de l'exp. 1).

### Jeu de données et activations denses (Max, PR #9 fusionnée le 06/12 ; run sur le cluster)
- Jeu : voir §2. `validate` passe (420 exemples, 50 % de « yes » par thème, aucune cible lisible dans le prompt hors IOI) ; `tests/test_dataset.py` vérifie qu'il est reproductible.
- `scripts/save_dataset_activations.py` : pour chaque exemple, (1) activations denses par `extract_activations` (mêmes réglages que `save_activations` : couches 16-30, 20 derniers tokens, LoRA désactivé, lot de 1), (2) génération gloutonne (au moins 8 tokens) et vérification : `model_correct` = le texte généré commence par la cible, à une frontière de mot (sensible à la casse) ; aussi probabilité et rang du premier token cible, entropie du token suivant. Sur le premier exemple, vérifie que `layer_L` = `hidden_states[L + 1]`. Écriture atomique par exemple, reprise après préemption. Le sbatch demande **1 RTX 3090** (24 Go, assez pour Qwen3-8B en bf16), 4 h.
- **Run du 12/12 (format chat du 11/12, §2) : fait et vérifié.** Job 99817 sur `sl-tp-br-522` (RTX 3090), 420 exemples en 3 min 16 (0,47 s par exemple, plus 3 min de chargement), aucune erreur ; contrôle `hidden_states[L + 1]` passé sur `facts-0001`. Sorties dans `outputs/dataset_activations/` sur le cluster, copie locale dans `../results_experiments/dataset_activations/` (hors Git, 988 Mo).
  - Vérifié sur la copie locale (12/12) : 420 fichiers complets (taille = celle de l'en-tête) ; dans tous, Qwen3-8B, bf16, pas de quantification, couches 16-30, 20 derniers tokens, `continue_final_message` = `true`, consigne « Continue the text. », transformers 5.22.2, torch 2.14.1 ; conversation enregistrée = `to_conversation(prompt)` ; `n_prompt_tokens` = 16 + tokens du prompt partout ; ids et champs de `all_validated.jsonl` identiques au jeu de `main` (champs de token compris).
- **Exactitude du modèle dense** (Qwen3-8B, cible entière, décodage glouton ; `summary.json`) : **351 / 370 exemples à cible = 94,9 %**. Même chiffre au premier token et sans la casse.

| Thème | Juste | p moyenne du 1er token cible | Détail |
|---|---|---|---|
| `arithmetic` | 100 / 100 | 1,00 | additions et soustractions 50 / 50 |
| `context` (IOI) | 86 / 100 | 0,67 | de 50 % (gabarits 02 et 06) à 100 % (03, 04, 07, 08, 10) selon le gabarit |
| `facts` | 116 / 120 | 0,96 | capitale 24 / 24, monument 22 / 22, langue 20 / 20, monnaie 20 / 22, deux sauts 30 / 32 |
| `predictable` (`high`) | 49 / 50 | 0,98 | expressions 30 / 30, code 19 / 20 |

  - Les 19 échecs (`invalid_ids`, texte dans `validation.jsonl`) :
    - `facts` (4) : la bonne réponse sous une autre forme (« Swiss franc », « Australian dollar », « Egyptian pound » pour la cible « franc », « dollar », « pound » ; « Farsi » pour « Persian »). La règle `model_correct` (le texte commence par la cible) les compte faux ; pas changée.
    - `context` (14) : le modèle donne un troisième personnage absent des deux noms (« the dog », « her mother », « the man »), pas le mauvais nom. La tâche IOI n'est pas faite dans ces cas.
    - `predictable` (1) : `predictable-0073`, « file » au lieu de « f ».
  - Paires (`pair_id`) : `facts` 56 / 60 avec les deux membres justes, 4 avec un seul ; `context` 38 / 50, 10 avec un seul, 2 avec aucun ; `arithmetic` 50 / 50. Les paires de `predictable` associent un exemple `high` à un `low` sans cible.
  - **`predictable` : l'étiquette `low` ne tient pas pour environ un quart des exemples.** Entropie du token suivant : `high` moyenne 0,02 nat (max 0,32), `low` moyenne 1,48 nat (médiane 1,39), mais 13 / 50 `low` sont sous 0,5 nat et 11 sont sous le maximum des `high`. Ex. : « public class App {\n    public static » (0,00, → « void main »), « Tuesday is the best » (0,00), « import neuralkit as » (0,03), « SELECT name FROM employees WHERE » (0,08). À voir avec Max : garder l'étiquette, ou classer par l'entropie mesurée (règle à fixer avant les passes sparses).
- **Ancien run (texte brut, PR #9)** : remplacé par celui-ci. Son `summary.json` donnait 318 / 378 = 84 % sur **428 exemples**, une version du jeu absente de Git (`facts` 128 dont 40 à deux sauts, contre 120 dont 32 dans `main`). **Comparaison avec le nouveau run non confirmée** (version du jeu en cours de vérification avec Max) : donnée interne, à ne pas citer dans l'article.

### Activations sparses du jeu (Léo, branche `feature/sparse_dataset`, codé et lancé le 17/12)
But : les activations du jeu à chaque niveau de sparsité (25, 40, 50, 60 %), obtenues par **le même code que les denses**, pour que la sparsité soit la seule différence.
- **Même script** que le dense (`scripts/save_dataset_activations.py`), option `--targets` (défaut `0 25 40 50 60`) : pour un niveau sparse, l'extraction (`extract_activations`) et la génération de vérification tournent dans `sparsify(model, T, n_dense_tokens=3)` (contexte `sparse_model`, sans effet pour le dense) ; format des prompts, couches, 20 tokens, LoRA désactivé, lot de 1 : inchangés. Le modèle est chargé une fois, les niveaux tournent l'un après l'autre.
- **Dense relancé dans le même job** (`dense/`, en premier) : référence des KL (même job, même GPU), et contrôle de reproductibilité du run du 12/12 (à comparer fichier par fichier au retour du run, puis supprimer la copie en trop).
- Pour un niveau sparse, en plus du format habituel :
  - `sparsity/<id>.safetensors` : `per_projection_token` [36 couches, 7 projections, n_tokens] (fraction des entrées coupées, NaN pour les 3 tokens intacts), passe d'extraction (prompt, toutes les couches) ;
  - dans `validations/<id>.json` : `sparsity` (MAC, tokens coupés seulement : `prompt_overall`, `prompt_per_layer`, `generation_overall`), `same_generation_as_dense`, `kl` : **KL(dense ‖ sparse) à chaque position** du prompt suivi de la continuation gloutonne du dense (lue dans `dense/validations/`), les deux passes forcées sur les mêmes tokens dans le même run, en float32 ; `kl_first_token` (prédiction de la cible) et `kl_continuation_mean` (moyenne sur la continuation, 6 à 8 tokens : la KL sur un seul token était trop bruitée, test du 01/12). Les logits ne sont pas enregistrés (~1 Go par niveau) : les contrôles à venir pourront calculer leur KL de la même façon ;
  - `model_correct` (fichier, `extra`, `all_validated.jsonl`) = exactitude du modèle **à ce niveau** ;
  - `summary.json` : en plus, sparsité et KL moyennes par thème, sparsité moyenne par couche.
- **Vérifications** au premier exemple de chaque niveau : hooks actifs sans rien couper (`n_dense_tokens` = 10^6) = dense **bit pour bit** ; activations du niveau différentes du dense, sparsité > 0 ; `layer_L` = `hidden_states[L + 1]` dans le bloc `sparsify`. Les niveaux sparses refusent de démarrer sans la référence dense.
- Testé avant le run : tests sans modèle (`tests/test_save_dataset_activations.py`, `test_teal.py`), et tout le pipeline sur CPU avec un Qwen3 aléatoire minuscule (36 couches, largeur 64 ; contrôle de largeur de `teal.py` contourné pour ce test seulement).
- Lancement : `sbatch scripts/slurm/save_dataset_activations.sbatch` (défauts : dense puis 25, 40, 50, 60 %). 1 RTX 3090, `sl-mee-br-502` exclu.

**Run du 17/12 : fait et vérifié.** Job 105877 sur `sl-tp-br-522` (RTX 3090, même nœud que le dense du 12/12), 41 min en tout : chargement 2 min 34, dense 3 min 22 (0,48 s par exemple), chaque niveau sparse ~8 min 30 (1,21 s par exemple). Aucune erreur, aucune reprise. Log : `logs/save-activations-105877.out` ; sorties sur le cluster dans `outputs/dataset_activations_sparse/`, copie locale dans `../results_experiments/dataset_activations_sparse/` (hors Git, 4,9 Go).
- **Vérifications** (log et copie locale, 17/12) :
  - dans le job, aux 4 niveaux : hooks actifs sans rien couper = dense bit pour bit, activations du niveau ≠ dense ; `hidden_states[L + 1]` passé aux 5 niveaux ;
  - copie locale : 5 × 420 fichiers d'activations et 4 × 420 fichiers `sparsity/` complets (taille = en-tête), aucun `.tmp` ; métadonnées attendues partout (Qwen3-8B, bf16, pas de quantification, couches 16-30, 20 tokens, `continue_final_message`, consigne, conversation = `to_conversation(prompt)`, `sparsity_target` / `n_dense_tokens` du niveau ; transformers 5.22.2, torch 2.14.1) ; aucun exemple sparse n'a des activations égales au dense ; KL exactement nulle sur les 3 tokens intacts ;
  - **dense relancé = run du 12/12, bit pour bit** : activations identiques pour les 420 exemples, champs des validations identiques (continuations, probabilités, rangs, `model_correct`), `summary.json` identique. Le pipeline est reproductible ; les deux copies denses sont interchangeables, une est à supprimer (pas encore décidé laquelle : celle du 17/12 est rangée avec les niveaux sparses).
- **Résultats (descriptifs, pas encore d'analyse ; détail, définitions et scripts dans `results/dataset_activations_sparse/`)** — sparsité MAC de la passe d'extraction, tokens coupés seulement, moyenne des 36 couches ; exactitude sur les 370 exemples à cible, écart au dense en points avec IC à 95 % (bootstrap apparié par paire `pair_id`) ; KL(dense ‖ sparse) en nats ; cosinus sur les positions enregistrées coupées :

| Niveau | Sparsité mesurée | Exactitude | écart vs dense [IC 95 %] | perdus / gagnés | 1er token changé | même génération que le dense | KL 1er token (moy. / méd.) | KL continuation (moy. / méd.) | cosinus dense / sparse (couches 16-30) |
|---|---|---|---|---|---|---|---|---|---|
| dense | – | 351 / 370 (94,9 %) | – | – | – | 420 / 420 | – | – | 1 |
| 25 % | 24,4 % | 348 (94,1 %) | -0,8 [-1,9 ; 0,0] | 3 / 0 | 8 / 420 | 271 / 420 | 0,006 / 0,0002 | 0,012 / 0,010 | 0,996 |
| 40 % | 38,7 % | 349 (94,3 %) | -0,5 [-1,6 ; +0,5] | 3 / 1 | 14 | 177 | 0,023 / 0,0005 | 0,057 / 0,049 | 0,984 |
| 50 % | 48,2 % | 349 (94,3 %) | -0,5 [-2,5 ; +1,1] | 6 / 4 | 24 | 126 | 0,059 / 0,0018 | 0,121 / 0,101 | 0,966 |
| 60 % | 57,7 % | 340 (91,9 %) | **-3,0** [-5,5 ; -0,8] | 15 / 4 | 39 | 63 | 0,101 / 0,0034 | 0,253 / 0,233 | 0,937 |

  - Sparsité mesurée un peu sous la cible (comme au test des premiers tokens : 24,6 / 39,2 / 49,0 / 58,5 % sur les prompts d'AObench), la même sur la génération (24,6 / 39,1 / 48,6 / 58,2 %). Par thème, écart d'au plus 1,7 point (à 50 % : `arithmetic` 48,8, `context` 48,8, `facts` 47,9, `predictable` 47,2 %).
  - **Par couche, la sparsité est presque plate** : à 50 %, de 46,7 % (couche 0) à 49,6 % (couche 33) ; à 60 %, de 55,6 à 60,2 %. Attendu avec les seuils de RoShift (même cible à chaque couche, §2) : à garder en tête pour RQ1.
  - **Par thème et par couche** (`sparsity_per_layer_theme.csv`, ajouté le 17/12 ; moyennes sans IC) : à 50 %, `arithmetic` dépasse tous les autres thèmes de 4 à 7 points dans les couches 0-5, puis rejoint les autres dès la couche 7 ; à partir de la couche 13, `context` est le plus coupé ou presque (jusqu'à +3 points, couche 34). Dans les couches 16-30, écart entre thèmes ≤ 1,8 / 2,6 / 3,0 / 3,3 points à 25 / 40 / 50 / 60 %. Les 13 tokens de gabarit coupés précèdent le prompt : leur sparsité est la même pour tous les exemples (identique bit pour bit pour les 331 contextes de moins de 32 tokens, à 0,3 point près au-delà, vérifié sur les fichiers `sparsity/` à 50 %) ; les écarts entre thèmes viennent donc des tokens du prompt, 28 % (`predictable`) à 55 % (`context`) des tokens coupés. Sparsité des seuls tokens du prompt : pas encore calculée.
  - **Exactitude : seul 60 % donne un écart dont l'IC exclut 0** (-3,0 points), surtout sur `context` (IOI) : -8 points [-16,1 ; -0,9] (86 → 78). Les changements sont presque tous dans `context` (3, 4, 9 et 16 des 3, 4, 10 et 19 changements à 25, 40, 50, 60 %). Les réponses IOI perdues ne donnent jamais l'autre nom : un troisième personnage ou objet (« the dog », « his brother », « the gardener »), comme les échecs du dense, ou un pronom (« him », « her ») ; les gagnées sont des échecs IOI du dense. `facts` : 1 perdu à 50 %, 3 à 60 %, tous à deux sauts (`facts-0092` « Swedish krona » = bonne réponse sous une autre forme ; `facts-0115` « France » au lieu de Paris, l'entité intermédiaire ; `facts-0111` « Latin » au lieu de « Italian »). `arithmetic` reste à 100 / 100 à tous les niveaux, avec une KL du 1er token quasi nulle (≤ 0,001), mais la suite de la génération change (même génération : 57, 21, 28, 7 / 100).
  - KL du 1er token : moyenne tirée par quelques exemples (médiane 30 fois plus petite ; max 2,6 à 50 %), comme au test du 01/12. KL sur la continuation : plus stable (médiane proche de la moyenne). Par thème à 50 % (1er token / continuation) : `predictable` 0,143 / 0,160, `context` 0,075 / 0,118, `facts` 0,024 / 0,075, `arithmetic` 0,0003 / 0,142.
  - Cosinus dense / sparse (positions enregistrées coupées, c'est-à-dire sans les 3 tokens intacts qui tombent dans les 20 derniers pour les prompts de 6 tokens ou moins ; gabarit compris) : la fenêtre 26-30 est la plus basse à chaque niveau, de très peu mais avec un IC apparié qui exclut 0 (vs 21-25 : -0,0008 à 25 %, -0,0043 [-0,0049 ; -0,0038] à 60 %). Par fenêtre à 60 % : 16-20 0,937, 21-25 0,939, 26-30 0,935. Par thème à 50 % : `arithmetic` 0,960 (le plus bas), `context` 0,972. Un premier calcul (17/12, sur les 20 positions, tokens intacts compris) donnait 0,967 et 0,939 à 50 et 60 % : remplacé par cette définition.
  - **Traçabilité** : `results/dataset_activations_sparse/` (README avec définitions, limites et commandes ; `per_level.csv`, `per_theme.csv`, `per_example.csv` d'où viennent toutes les tables, `sparsity_per_layer.csv`, `cosine_per_layer.csv`, `accuracy_changes.csv`, `checks.json`) ; scripts `check.py` (vérifications ci-dessus, `"failed": []`), `load.py` (sorties brutes → CSV), `stats.py` (tables et IC, depuis `per_example.csv` seul, graine 0, sorties identiques d'un lancement à l'autre). Les sorties brutes (4,9 Go) ne sont pas dans Git : à mettre dans `raw/` (et le dense du 12/12 dans `raw_dense_1212/`) pour relancer `check.py` et `load.py`.

### Évaluation de l'oracle sur le jeu de données (Max, branche `feature/oracle_experiment`, 28/12)
But : interroger l'oracle v3 (`ceselder/qwen3-8b-ao-v3-best`, en bf16 sans quantification, sans hook TEAL) sur les 420 exemples × 3 fenêtres (`21-25`, `16-20`, `26-30`) × 5 niveaux (`dense`, `target_25`, `target_40`, `target_50`, `target_60`), soit **15 combinaisons × 1 174 questions = 17 610 questions**.
- **Script** : `scripts/run_oracle_on_dataset.py` + `scripts/slurm/run_oracle_on_dataset.sbatch` (1 RTX 3090, `sl-mee-br-502` exclu, `--open-mode=append`). Batching GPU (`--batch-size 16`) via `AObench.utils.eval.run_evaluation` (réponses texte gloutonnes, `max_new_tokens=32`) + `run_binary_evaluation` (scoring `logsumexp` sur les variantes mono-token de `Yes`/`No` → `yes_logit`, `no_logit`, `yes_minus_no_logit`, `p_yes` et **AUROC**). Sauvegarde atomique par exemple (`examples/<id>.json`), contrôle de `settings.json` à la reprise, agrégation dans `responses.jsonl`, `summary.json` et `summary.csv`.
- **Run complet du 28/12 : fait** (~2 h sur RTX 3090). Sorties dans `outputs/oracle_dataset_eval/` (hors Git) et copiées sur le Drive `procom/dataset/oracle_dataset_eval/`.
- **Premiers résultats descriptifs** (`outputs/oracle_dataset_eval/summary.csv`, toutes les 1 174 questions ; filtré sur `dense_model_correct` ~+0,6 à +1,2 pt) :

| Fenêtre / niveau | Exactitude texte | AUROC `yes_no` | `facts` (acc / AUROC) | `context` (acc / AUROC) | `arithmetic` (acc / AUROC) | `predictable` (acc / AUROC) |
|---|---|---|---|---|---|---|
| **21-25** · dense | 61,4 % | 0,663 | 86,3 % / **0,986** | 45,7 % / 0,269 | 54,5 % / 0,626 | 43,6 % / 0,726 |
| **21-25** · 25 % | 61,2 % | 0,662 | 84,9 % / 0,986 | 45,7 % / 0,260 | 56,0 % / 0,614 | 43,6 % / 0,724 |
| **21-25** · 40 % | 60,8 % | 0,660 | 86,1 % / 0,987 | 45,0 % / 0,274 | 52,0 % / 0,579 | 44,0 % / 0,730 |
| **21-25** · 50 % | 61,4 % | 0,666 | 85,6 % / 0,984 | 44,3 % / 0,284 | 55,0 % / 0,588 | 46,0 % / 0,691 |
| **21-25** · 60 % | 61,2 % | 0,658 | 84,9 % / 0,982 | 45,7 % / 0,259 | 52,0 % / **0,563** | 46,8 % / **0,667** |
| **16-20** · dense / 60 % | 57,6 % / 57,0 % | 0,705 / 0,712 | 90,8 % / 0,977 → 0,980 | 42,7 % / 0,267 → 0,271 | 36,0 % / 0,567 → 0,563 | 36,4 % / 0,649 → 0,622 |
| **26-30** · dense / 60 % | 56,4 % / 58,4 % | 0,632 / 0,630 | 78,3 % / 0,952 → 0,964 | 42,0 % / 0,347 → 0,306 | 51,0 % / 0,549 → 0,539 | 40,8 % / 0,583 → 0,586 |

- **Observations clés (analyse statistique + IC à faire dans `results/`)** :
  - **`facts`** : l'oracle lit presque parfaitement les faits dès `16-20` et `21-25` (AUROC **0,986**, exactitude 86–91 %), et ce signal reste quasi intact jusqu'à 60 % de sparsité.
  - **`predictable` et `arithmetic`** (fenêtre `21-25`) : baisse nette de l'AUROC à partir de 40–50 % (`predictable` : 0,726 → 0,667 à 60 % ; `arithmetic` : 0,626 → 0,563 à 60 %). Sur `arithmetic`, l'oracle souffre d'un biais « Yes » en génération libre tout en citant parfois le bon nombre exact (`81`, `46`) dans sa justification.
  - **`context` (IOI)** : **AUROC inversé (0,26–0,35 < 0,5)** sur les questions `yes_no` ! Comme les deux prénoms apparaissent dans les 20 tokens lus, l'oracle répond souvent « Yes » aux deux et donne un logit « Yes » plus élevé au prénom **répété** (le sujet, vu 2 fois) qu'au prénom cible (vu 1 fois) — limite importante à analyser (notamment en comparant avec le dernier token seul ou les questions `candidates`).

### Article (Overleaf, mis à jour le 17/12/2026)
Rédigé en anglais, gabarit NeurIPS 2026 en mode `[preprint]`, sur Overleaf (pas dans le dépôt). Style : phrases courtes et factuelles, « we », hypothèses présentées comme à tester, limites dites franchement ; notes de travail en `\todo{...}` rouges. Les figures viennent des dossiers `results/*/figures/` (à téléverser dans `figures/` sur Overleaf).

Plan et état :
1. Introduction (RQ1-RQ3 de l'article, voir §1) ; résumé et contributions encore en `\todo` (plans à jour avec l'exp. 2).
2. Contexte : §2.1 TEAL seul (pourquoi TEAL en 5 points, seuils de RoShift ; Deja Vu, Wanda, OWL ne sont plus cités qu'en introduction, à la demande de l'équipe) ; §2.2 Activation Oracles, AObench.
3. Cadre : modèles, notation (v = sortie de la couche ℓ ; ρ = sparsité en MAC, équation `eq:mac-sparsity`), matériel.
4. Expérience 1 (fenêtres de couches) : complète.
5. Sparsité : §5.1 méthode (hooks, oracle dense, 4 cibles gardées, 3 premiers tokens denses) ; §5.2 les deux tests rapides (transfert des seuils, premiers tokens), un paragraphe chacun, détails en annexe.
6. **Expérience 2** (oracle sur cible coupée) : volontairement plus courte que l'exp. 1, renvoie à son protocole ; pas de section « hypothèses » (aucune attente avant le run) ; tableau `tab:exp2-delta`, figure `exp2_change_vs_dense.png`, conséquences pour la suite.
7. Jeu de données (17/12) : §7.1 thèmes (tableau `tab:dataset`, paires, questions fermées), §7.2 format des prompts (pourquoi le tour assistant ouvert), §7.3 stockage dense et sparse, §7.4 contrôle qualité (exactitude du dense, étiquettes `low` de `predictable` en limite connue, vérifications du run). Reste en `\todo` : règle pour les paires à un seul membre juste, vérification de l'oracle sur le jeu. Pas d'hypothèses par thème (aucune écrite avant les runs) ; la phrase de l'introduction qui en annonçait a été retirée.
8. §8.1 (RQ1, 17/12) : sparsité par couche et par thème (figure `dataset_sparsity_per_layer.png`) ; §8.2 à 8.4 : `\todo`.
9. §9.1 (17/12) : exactitude, KL, cosinus par niveau (tableau `tab:dataset-effect`) et par thème (figure `dataset_effect_per_theme.png`, tableau `tab:dataset-per-theme` en annexe) ; §9.2 patching, §10, §11 : `\todo`.
- Les figures du jeu viennent de `results/dataset_activations_sparse/figures/` (à téléverser dans `figures/` sur Overleaf). Bibliographie (17/12) : ROME (Meng et al. 2022), IOI (Wang et al. 2023), arithmétique (Stolfo et al. 2023), CALM (Schuster et al. 2022), correction de Holm (exp. 1).
- Annexes : reproductibilité (exp. 1, exp. 2, notebooks de test), résultats détaillés de l'exp. 1 et de l'exp. 2 (par éval, sparsité mesurée), détails des deux tests rapides.

Points à vérifier dans l'article :
- L'introduction (2e paragraphe), RQ1 et le plan du résumé supposent une sparsité qui varie par couche ; avec les seuils de RoShift, elle est presque plate (§3, activations sparses du jeu). Décision du 17/12 : laisser un `\todo` dans l'article, RQ1 à reformuler par l'équipe.
- Ligne 25 % du tableau des seuils (`tab:thresholds`) vide : nos chiffres BoolQ / CommonsenseQA à 25 % n'ont pas été notés.
- À relire dans les PDF : détails de la calibration de TEAL (quantiles, répartition gloutonne par couche), affirmation « 99 % des tokens » du §5.4.3 de TEAL, origine des baisses 1,2 / 2,4 / 6,6 de RoShift (tableaux 14 et 19).
- L'article ne dit pas que l'oracle donne la même réponse sur les activations enregistrées (exécution Colab de `tutorial_saving_activations.ipynb` non confirmée) : à ajouter une fois vérifié.

---

## 4. Points d'attention

- Le mot « oracle » désigne ici l'**Activation Oracle** (un LLM lecteur). Ne pas le confondre avec l'« oracle top-k » (sélecteur parfait des k meilleurs neurones) qui apparaît dans les anciens fichiers `plan/` et `etat-de-l-art/erreur-minimale-sparse.md`.
- Deux oracles apparaissent dans le dépôt : celui de Karvonen (une couche à 50 %, dans `tutorial_colab_oracle.ipynb`, tutoriel seulement) et l'oracle v3 (5 couches, via AObench), qui est celui du projet. Les `ask_oracle` du tutoriel et d'`aobench.py` ne sont pas interchangeables.
- Ces anciens fichiers décrivent une **autre piste** (plancher et plafond de l'erreur d'un LLM sparse, sur GPT-2) qui **n'a pas été retenue**. Seule idée réutilisée : le score |a_j| · ‖w_j‖, qui est celui de WINA.
- L'oracle n'a jamais vu d'activations coupées : s'il se trompe, est-ce l'information qui manque ou lui qui est hors distribution ? Parades : témoins T5/T6, contrôles aléatoires et bruit, **AObench rejoué sur activations coupées**.
- Risque principal du planning : la mise en œuvre de la sparsité. Priorité au hook commun et à TEAL.
- **Jeu de données en texte brut et règle des premiers tokens : réglé le 11/12** (tour utilisateur fixe + prompt dans le tour assistant ouvert, §2 « Format des prompts du jeu »). Les activations en texte brut (les 3 premiers tokens y étaient du contenu, laissé dense) sont remplacées par le run du 12/12 (§3), à utiliser pour les passes sparses.
- Petits défauts du code du jeu, non corrigés : `docs/dataset_card.md` est cité (champ `source`, docstrings) mais n'existe pas ; `filter_with_model.py` fait en partie double emploi avec la vérification du script.

---

## 5. Prochaines étapes

Priorités immédiates (nov. – déc., S9 à S14) :
1. **Format des fichiers d'activations : figé** (un fichier par exemple, §2). Plus besoin de données factices : les activations denses du vrai jeu existent (§3).
2. **Module `activations/`** : extraction et enregistrement de v_dense faits (§3). v_sparse : **fait le 17/12** (§3 « Activations sparses du jeu », 4 niveaux, dense relancé identique bit pour bit au 12/12). Reste : supprimer une des deux copies denses. Δv se calcule à partir des fichiers. Rangement final dense + sparse à décider avant publication.
3. **Module `sparsity/`** : TEAL fait (§3), à vérifier sur Colab. Restent les masques enregistrables et les contrôles (aléatoire, bruit).
   - **Premiers tokens : fait** (valeur 3, §2 et §3). Un prompt plus court que 23 tokens (« Monday, Tuesday, » = 16) laisse l'oracle lire des tokens de gabarit intacts.
4. **Métriques de sortie** : perplexité, KL dense / sparse, exactitude, sparsité réalisée.
5. **Module `dataset/` : fait** (4 thèmes, 420 exemples, questions fermées, deux sauts dans `facts` ; §2), activations denses enregistrées sur le cluster (§3). Restent :
   - format décidé le 11/12 : **codé, run dense fait le 12/12** (94,9 % d'exactitude, §3) ;
   - étiquette `low` de `predictable` : environ un quart des exemples sont en fait prévisibles (§3), à revoir avec Max ;
   - règle de filtrage (`model_correct`) et sort des paires dont un seul membre est juste ;
   - pas de question libre (Q1) ni de prédiction des tokens suivants (Q2) dans le jeu : à décider.
6. **AObench sur activations coupées** (expérience 2) : **fait** (§3). L'oracle reste utilisable ; à 50-60 %, tenir compte d'une perte de 2 à 5 points d'agrégat. Pour séparer information effacée / oracle hors distribution / étiquettes du dense, il faudra les contrôles (masque aléatoire, bruit de même norme) et nos propres données.
7. Liens des sorties brutes : exp. 2 fait (README), exp. 1 cité dans l'article mais encore en TODO dans `results/aobench_layer_sweep/README.md`.
8. Article : traiter les « points à vérifier » du §3 « Article ».

Ensuite : passes sparses sur tout le jeu (**faites le 17/12**, §3) ; interroger l'oracle sur les activations denses et sparses du jeu (**fait le 28/12**, §3), puis analyses statistiques (IC par bootstrap, sous-types `two_hop`, rôle du biais IOI), run sur Δv (`--mode delta`, RQ3), contrôles (masque aléatoire, bruit gaussien), démonstrateur et article (janvier – mars, revues S16 et S25).

---

## 6. Journal (une ligne par push, la plus récente en haut)

- 28/12/2026 · `feature/oracle_experiment` · script `scripts/run_oracle_on_dataset.py` (+ sbatch + `tests/test_run_oracle_on_dataset.py`) pour interroger l'oracle v3 en bf16 (batching GPU, reprise atomique, scoring `logit(Yes) − logit(No)` + AUROC, option `--mode delta`) ; run complet des 15 combinaisons (5 niveaux × 3 fenêtres, 17 610 questions) fait sur le cluster et déposé sur Drive (`procom/dataset/oracle_dataset_eval/`) ; résultats descriptifs ajoutés au §3 de `CONTEXTE.md`.
- 17/12/2026 · `feature/sparse_dataset` · article mis à jour (hors dépôt) avec le jeu et ses activations dense / sparses : §3.3, §7 rempli, §8.1 (RQ1), §9.1 (KL, exactitude, cosinus), annexes A et « dataset », limites ; 5 références ajoutées. `results/dataset_activations_sparse/` : `scripts/figures.py` et `figures/` (2 figures), `sparsity_per_layer_theme.csv` (ajouté à `load.py`, écrit à partir des `validation.jsonl` seuls), README.

- 17/12/2026 · `feature/sparse_dataset` · run des 5 niveaux fait sur le cluster (job 105877, 41 min) et vérifié : fichiers complets, hooks vérifiés bit pour bit, dense relancé identique au 12/12 ; résultats descriptifs au §3 (sparsité mesurée 24,4 / 38,7 / 48,2 / 57,7 %, exactitude 94,1 / 94,3 / 94,3 / 91,9 % contre 94,9 %, pertes surtout sur IOI, sparsité presque plate par couche, KL et cosinus).
- 17/12/2026 · `feature/sparse_dataset` · `results/dataset_activations_sparse/` : README, tables avec IC (bootstrap apparié par paire), `per_example.csv`, `checks.json`, scripts `check` / `load` / `stats` pour retrouver chaque chiffre ; §3 corrigé (25 % : 94,1 % et non 94,0 ; écart entre thèmes 1,7 point ; cosinus sur les seules positions coupées ; erreurs de `facts` et d'IOI décrites d'après les textes).
- 17/12/2026 · `feature/sparse_dataset` · activations sparses du jeu : `save_dataset_activations.py` étendu aux niveaux TEAL (`--targets`, `--n-dense-tokens`, un dossier par niveau, dense relancé en premier comme référence), sparsité par couche × projection × token (`sparsity/`), KL dense / sparse à chaque position, vérification des hooks bit pour bit ; `SparsityRecord.per_projection_token` ; `sparsity_target` / `n_dense_tokens` vérifiés à la reprise (`procom.activations`) ; sbatch : `--exclude=sl-mee-br-502` ; tests. Pas encore lancé.
- 12/12/2026 · `feature/prompt_template` · run dense du jeu au format chat fait sur le cluster (job 99817) et vérifié : 420 fichiers, 94,9 % d'exactitude, échecs, paires, étiquette `low` de `predictable` (§3) ; ancien run en texte brut remplacé, comparaison non confirmée ; nœud `sl-mee-br-502` en panne (§3, Infrastructure).
- 11/12/2026 · `feature/prompt_template` · format des prompts du jeu codé : `procom.dataset.chat_format`, option `continue_final_message` de `procom.activations`, `save_dataset_activations.py` passé à ce format (chemin par défaut corrigé), tests ; run sur le cluster à relancer (§2).
- 11/12/2026 · `main` · `CONTEXTE.md` mis à jour avec le travail de Max (jeu de données au §2, run du cluster et exactitude du modèle dense au §3, étapes au §5) ; **décision sur le format des prompts du jeu** (tour utilisateur fixe + tour assistant ouvert, 20 tokens ; pourquoi, ce que fait AObench, ce qu'il faut coder : §2) ; commentaires corrigés dans `dataset/schema.py` et `build_facts.py` (aucun changement de code).
- 06/12/2026 · `llm_checking_and_activations` (PR #9, Max) · module `src/procom/dataset/` (4 thèmes, 420 exemples, questions fermées, deux sauts), `scripts/save_dataset_activations.py` + sbatch (activations denses + vérification des réponses), tests ; `CONTEXTE.md` non mis à jour. Run complet ensuite sur le cluster (hors Git).
- 04/12/2026 · `feature/AObench_sparse` · article mis à jour sur Overleaf : §2.1 TEAL et RoShift, notation ρ en MAC, §5 méthode de sparsité et tests rapides, nouvelle section expérience 2, format de stockage, annexes ; bibliographie (RoShift, attention sinks, Alpaca, BoolQ, CommonsenseQA ; TEAL à ICLR 2025). `CONTEXTE.md` : section « Article », décisions du 04/12 (4 niveaux gardés, RQ de la présentation S9 abandonnées), seuils de même cible à chaque couche.

- 03/12/2026 · `feature/AObench_sparse` · résultats de l'expérience 2 (`results/aobench_sparsity_sweep/` : README, stats par bootstrap apparié, figures, scripts ; sorties brutes dans `raw/`, ignoré) ; message du juge compté par appel ; `--open-mode=append` dans les sbatch.
- 02/12/2026 · `feature/AObench_sparse` · expérience 2 : `aobench.sparse_target` (cible coupée par TEAL pendant ses lectures, oracle dense), `run_sweep(sparsity_target, n_dense_tokens)` avec sparsité mesurée par éval, `collect_sparsity`, `plot_sparsity_sweep` ; `sparsify(record=...)`, `new_record`, `SparsityRecord.n_passes` ; script `scripts/aobench_sparsity_sweep.py` (+ `--check`) et sbatch ; tests. Pas encore lancée.
- 01/12/2026 · `feature/TEAL_dense_token_calibration` · ajout de `notebooks/test_dense_tokens.ipynb` (choix de `n_dense_tokens` par la KL dense / sparse sur 60 prompts d'AObench) et de ses résultats (`results/dense_token/`) : valeur retenue 3, désormais par défaut dans `sparsify`, par la règle fixée à l'avance (KL trop bruitée pour départager 0, 3 et 5).
- 30/11/2026 · `feature/TEAL_implementation` · ajout de TEAL (`src/procom/sparsity/teal.py`, `tests/test_teal.py`) et de la démo `notebooks/tutorial_teal_sparsity.ipynb` ; branchement à AObench décrit au §5.
- 29/11/2026 · `feature/test_base_thresholds` · ajout `notebooks/test_base_thresholds.ipynb` (test des seuils TEAL de RoShift sur Qwen3-8B) et `RoShift_thresholds/` (CSV) ; §2 recentré sur TEAL (7 projections, seuils de RoShift ; WINA et ablation mises de côté) ; `README.md` mis à jour ; test des premiers tokens noté au §5.
- 28/11/2026 · `feature/saving_activations` · module `src/procom/activations/` (safetensors, un fichier par exemple, couches 16-30, 20 derniers tokens), `aobench.ask_oracle_about_activations`, notebook `tutorial_saving_activations.ipynb`, `tests/test_activations.py`, exception dans `.gitignore` ; `CONTEXTE.md` repris de `feature/sparsity-rate-notebook` et mis à jour.
- 27/11/2026 · `feature/sparsity-rate-notebook` · ajout `notebooks/sparsity_rates_teal_wina.ipynb` (hook `down_proj`, calibration TEAL/WINA par tolérance, sparsité locale/globale) ; `CONTEXTE.md` versionné, carte §0 + journal §6.
