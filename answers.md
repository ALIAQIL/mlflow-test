# Questions d'Analyse — Réponses

## Q1 — Bugs logiciels vs bugs ML

Un bug logiciel classique se manifeste par une exception ou un crash visible (SyntaxError,
TypeError, KeyError) qui bloque l'exécution immédiatement. Le développeur est alerté et
doit corriger avant de continuer. En revanche, un bug ML silencieux ne produit aucune
erreur : le code s'exécute normalement, retourne des résultats numériques plausibles,
mais ces résultats sont faux. C'est précisément ce qui rend les bugs ML plus dangereux :
ils passent inaperçus.

Deux exemples concrets en production :
1. **Feature mismatch en inférence** : le modèle en production reçoit des features dans un
   ordre différent de l'entraînement. Aucune erreur, mais les prédictions sont aléatoires.
   Un test vérifiant l'ordre des colonnes (assert list(df.columns) == expected_order)
   détecterait ce bug.
2. **Normalisation incohérente** : les données d'entraînement sont normalisées avec MinMax
   (0-1) mais les données de production avec StandardScaler (moyenne=0, écart-type=1).
   Le modèle produit des scores hors distribution. Un test comparant les statistiques
   des données d'entrée détecterait l'anomalie.

## Q2 — Importance du stratify

Le dataset Pima Indians contient 768 observations avec ~35% de positifs (268 cas diabétiques).
Sans stratify=y, le split 80/20 produit un test set de 154 échantillons. Au pire cas, la
distribution binomiale permet un écart-type de sqrt(p(1-p)/n) = sqrt(0.35×0.65/154) ≈ 0.038.

Cela signifie qu'avec une probabilité non négligeable (~32%), le test set peut s'écarter de
plus d'un écart-type du ratio attendu. Par exemple, au lieu de 35% de positifs, on pourrait
avoir 28% ou 42%. Sur un test set de 154 échantillons, cela représente 10-11 cas de plus ou
de moins que la moyenne attendue.

L'impact sur les métriques : si le test set contient plus de négatifs que la normale, la
précision sera artificiellement gonflée (le modèle prédit correctement les majoritaires).
Inversement, un test set sur-représenté en positifs pénalisera injustement le modèle.
Le ROC-AUC peut varier de ±0.03, ce qui est significatif pour des décisions de déploiement.

## Q3 — Data leakage en production

Le data leakage se produit lorsque le StandardScaler est fitté sur l'ensemble complet du
dataset (train + test) avant le split. Les statistiques du test set (moyenne, écart-type)
sont donc "connues" du modèle pendant l'entraînement. En validation, le modèle obtient
ROC-AUC = 0.87 car il bénéficie indirectement d'informations sur les données de test.

En production, les nouvelles données ont des statistiques différentes de celles du dataset
d'entraînement. Le scaler applique une transformation basée sur des statistiques "contaminées"
qui ne correspondent plus à la réalité. La dégradation à ROC-AUC = 0.73 reflète la
performance réelle du modèle sans l'avantage du leakage.

Responsabilité envers les patients : en contexte médical, cette dégradation peut entraîner
des faux négatifs (patients diabétiques non détectés). L'équipe ML a une responsabilité
éthique et légale de garantir que les métriques de validation reflètent fidèlement la
performance réelle. Déployer un modèle avec des métriques gonflées par du leakage constitue
une négligence professionnelle pouvant avoir des conséquences directes sur la santé des
patients.

## Q4 — Valeur ajoutée des tests pour MLflow

Si le code contient le Bug 4 (ROC-AUC calculé sur y_pred au lieu de y_proba), les courbes
MLflow affichent des valeurs systématiquement sous-estimées. Par exemple, un vrai AUC de
0.82 apparaîtra comme 0.73. Les courbes de progression semblent cohérentes entre les runs,
mais toutes les valeurs sont fausses. MLflow ne fait que tracer ce qu'on lui donne :
"garbage in, garbage out".

Les tests unitaires et MLflow sont complémentaires :
- **Les tests** garantissent la **correctitude du calcul** : ils vérifient que chaque
  métrique est calculée avec les bonnes formules et les bonnes entrées.
- **MLflow** garantit la **traçabilité et la comparabilité** : il permet de suivre
  l'évolution des métriques dans le temps, de comparer des expériences, et de reproduire
  les résultats.

Sans tests, MLflow trace des métriques potentiellement fausses avec une apparence de
rigueur scientifique. Sans MLflow, les tests valident le code mais ne permettent pas de
suivre la dérive des performances dans le temps. Les deux ensemble forment un système de
garantie complet.

## Q5 — TDD en Machine Learning

Le TDD (écrire les tests avant le code) est partiellement applicable en ML. Il est naturel
pour les aspects "software engineering" du pipeline, mais difficile pour les aspects
"recherche/exploration".

**3 situations où le TDD est naturel en ML :**
1. **Validation des données** : on peut écrire des tests spécifiant le format attendu
   (colonnes, types, plages de valeurs) avant d'implémenter le chargement.
2. **Interface des fonctions** : les signatures, types de retour, et structures de données
   peuvent être spécifiés par des tests avant l'implémentation.
3. **Métriques et évaluation** : on peut définir des cas de test avec des résultats attendus
   (classifieur parfait → accuracy=1.0) avant d'implémenter la fonction de calcul.

**2 situations où le TDD est difficile en ML :**
1. **Sélection de modèle et hyperparamètres** : on ne peut pas tester à l'avance quel
   modèle performera le mieux — c'est un processus empirique d'expérimentation.
2. **Feature engineering exploratoire** : la création de nouvelles features est un processus
   créatif et itératif où le résultat attendu n'est pas connu à l'avance.

**Méthodologie adaptée — "TDD hybride" :**
- Phase 1 (exploration) : écrire du code exploratoire sans tests, tester des hypothèses.
- Phase 2 (cristallisation) : une fois l'approche validée, écrire les tests pour les
  composants stables (preprocessing, évaluation, pipeline).
- Phase 3 (production) : TDD strict pour toute modification du code de production.
- Maintenir des tests de régression sur les métriques du meilleur modèle (baseline).

Cette approche pragmatique reconnaît que le ML combine recherche (où le TDD est difficile)
et ingénierie (où le TDD est essentiel).
