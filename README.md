# Recommender system avec embeddings de modèle de langue (MovieLens)

Ce dépôt contient une implémentation **reproductible** d’un système de recommandation basé sur :
- un **baseline Matrix Factorization** (**PMF** via `cornac`)
- un modèle **content-based** basé sur des **embeddings de texte** (MiniLM via `transformers`)
- un **hybride** (combinaison MF + contenu), et une variante qui ajoute les **genres**.

## Données
- Dataset : **MovieLens `ml-latest-small`** (ratings + movies + tags)
- Texte item : `title + genres + tags` (concaténés)

Le script télécharge automatiquement le dataset depuis GroupLens.

## Métriques
- **Recall@10**
- **NDCG@10**
(ground-truth = items du test avec `rating >= 4.0`)

## Installation

### Option 1 — venv (Linux/Mac)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### Option 2 — conda
```bash
conda create -n reco-emb python=3.10 -y
conda activate reco-emb
pip install -r requirements.txt
```

> Remarque : `cornac` et `torch` peuvent prendre un peu de temps à installer selon ta machine.

## Exécution (pipeline complet)

```bash
python scripts/run_all.py
```

Cela va :
1. Télécharger MovieLens (`data/`)
2. Faire un split **user-wise** (80/20 pour les users avec ≥ 5 ratings)
3. Entraîner **PMF (MF baseline)** et sauvegarder `models/pmf_cornac.pkl`
4. Calculer les embeddings (MiniLM) et sauvegarder `models/minilm_emb.pkl`
5. Évaluer **MF**, **Hybrid v2**, **Hybrid v3**
6. Sauvegarder les résultats dans `results/` (json + figures)

## Évaluer un “checkpoint” déjà entraîné

Si `models/pmf_cornac.pkl` et `models/minilm_emb.pkl` existent :
```bash
python scripts/evaluate_checkpoint.py
```

## Structure
```
.
├─ notebooks/              # ton notebook d’origine
├─ src/                    # code réutilisable
├─ scripts/                # scripts CLI
├─ models/                 # checkpoints (pickles)
├─ results/                # métriques + figures
└─ data/                   # dataset téléchargé
```

## Créer le repo GitHub et pousser le code

### Avec git (classique)
```bash
git init
git add .
git commit -m "Initial commit: recommender with LM embeddings"
```

Ensuite sur GitHub : crée un repo vide (sans README), puis :
```bash
git remote add origin https://github.com/<USER>/<REPO>.git
git branch -M main
git push -u origin main
```

### Avec GitHub CLI (si tu l’as)
```bash
gh repo create <REPO> --public --source=. --remote=origin --push
```

## Notes (report 2 pages)
Dans le rapport, tu peux décrire :
- pipeline data + split user-wise
- baseline PMF (MF)
- embeddings : MiniLM (texte item)
- hybrid : combinaison de scores + normalisation + likes-only pour le profil user
- comparaison Recall@10 / NDCG@10 + petit commentaire sur ce qui marche / ne marche pas
