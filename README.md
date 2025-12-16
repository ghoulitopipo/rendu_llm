# Rapport Final du mini projet LLM

## 1. Programme Python

Voici le Dataset avec lequel on va travailler. celui ci est basé sur la nourriture :

```python
food_dataset = [
    {'question': 'What is the main ingredient in guacamole?', 'ref_answer': 'Avocado'},
    {'question': 'Which country is famous for inventing pizza?', 'ref_answer': 'Italy'},
    {'question': 'What type of fruit is a tomato?', 'ref_answer': 'Botanically a fruit, culinarily a vegetable'},
    {'question': 'What is sushi typically made of?', 'ref_answer': 'Vinegared rice, seafood, and vegetables'},
    {'question': 'Which spice is known as \"red gold\"?', 'ref_answer': 'Saffron'},
    {'question': 'What is the primary ingredient in hummus?', 'ref_answer': 'Chickpeas'},
    {'question': 'Which cuisine uses a wok for cooking?', 'ref_answer': 'Chinese cuisine'},
    {'question': 'What is the national dish of Spain?', 'ref_answer': 'Paella'},
    {'question': 'What kind of meat is traditionally used in a B.L.T. sandwich?', 'ref_answer': 'Bacon'},
    {'question': 'Which famous French sauce is made with egg yolk and butter?', 'ref_answer': 'Hollandaise sauce'},
    {'question': 'What is kombucha made from?', 'ref_answer': 'Fermented tea'},
    {'question': 'Which vegetable is essential for making borscht?', 'ref_answer': 'Beetroot'},
    {'question': 'What is the main ingredient in pesto sauce?', 'ref_answer': 'Basil'},
    {'question': 'Explain the difference between baking and roasting.', 'ref_answer': 'Baking is typically used for foods that lack structure like cakes and breads, while roasting is used for solid foods like vegetables and meats to achieve browning.'},
    {'question': 'How is chocolate made from cocoa beans?', 'ref_answer': 'Cocoa beans are fermented, dried, roasted, and then ground into a paste called chocolate liquor, which is separated into cocoa solids and cocoa butter.'},
    {'question': 'Why does cutting onions make you cry?', 'ref_answer': 'Cutting onions releases a gas called syn-propanethial-S-oxide, which reacts with the moisture in your eyes to form mild sulfuric acid, causing tears.'},
    {'question': 'Describe the Maillard reaction in cooking.', 'ref_answer': 'It is a chemical reaction between amino acids and reducing sugars that gives browned food its distinctive flavor and color, like on seared steak or toasted bread.'},
    {'question': 'What is the role of gluten in baking?', 'ref_answer': 'Gluten is a protein network that forms when flour is mixed with water, providing structure, elasticity, and the ability to trap gas bubbles so the dough can rise.'}
]
```

### 1.1. Modèle Utilisé

Pour cette étude, nous avons utilisé le modèle **FLAN-T5-XL** (3 milliards de paramètres) de Google.

### 1.2. Exemples de Sorties du Modèle

Voici les premiers exemple de sortes que le LLM a proposé :

#### **Zero-Shot**
Sans aucun exemple contextuel, le modèle produit des réponses souvent incomplètes ou imprécises :

```
Q: Explain the difference between baking and roasting.
Ref: Baking is typically used for foods that lack structure like cakes and breads, while roasting is used for solid foods like vegetables and meats to achieve browning.
LLM: Roasting is done in a cast iron pan.
--------------------------------------------------
Q: How is chocolate made from cocoa beans?
Ref: Cocoa beans are fermented, dried, roasted, and then ground into a paste called chocolate liquor, which is separated into cocoa solids and cocoa butter.
LLM: The beans are roasted and ground into chocolate.
--------------------------------------------------
Q: Why does cutting onions make you cry?
Ref: Cutting onions releases a gas called syn-propanethial-S-oxide, which reacts with the moisture in your eyes to form mild sulfuric acid, causing tears.
LLM: onion sensitivity causes itching and burning
```

#### **One-Shot**
Avec un seul exemple, le modèle commence à structurer ses réponses de manière plus cohérente.

```
Q: Why does cutting onions make you cry?
Ref: Cutting onions releases a gas called syn-propanethial-S-oxide, which reacts with the moisture in your eyes to form mild sulfuric acid, causing tears.
LLM: onions cause sneezing
--------------------------------------------------
Q: Describe the Maillard reaction in cooking.
Ref: It is a chemical reaction between amino acids and reducing sugars that gives browned food its distinctive flavor and color, like on seared steak or toasted bread.
LLM: It combines with the substrate, causes the particles to turn brown and become crisp and crisp, and the resulting brown crust has a crisp golden color.
--------------------------------------------------
Q: What is the role of gluten in baking?
Ref: Gluten is a protein network that forms when flour is mixed with water, providing structure, elasticity, and the ability to trap gas bubbles so the dough can rise.
LLM: hydrate

```

#### **Few-Shot (3-Shot)**
Avec trois exemples démonstratifs, le modèle génère des réponses plus précises et détaillées :

```
Exemples utilisés: [Which country is famous for inventing pizza?, What type of fruit is a tomato?, Which spice is known as "red gold"?]
--------------------------------------------------
Q: What is the role of gluten in baking?
Ref: Gluten is a protein network that forms when flour is mixed with water, providing structure, elasticity, and the ability to trap gas bubbles so the dough can rise.
LLM: It is the protein component of dough
```

Bien que toujours succincte, la réponse Few-Shot capture le concept principal (protéine, composant structurel) de manière plus fidèle que la version Zero-Shot.

Le code pour graphes et les test sont disponnible a la fin du notebook.

---

## 2. Analyse des Résultats

### 2.1. Efficacité des Approches de Prompting (Zero, One, N-Shot)

Le graphique ci-dessous illustre la performance moyenne du ROUGE-L pour chaque approche de prompting.

![Figure 1 : Performance du n-shot](img/n-shots_graph.png)

**Conclusion :** L'approche Few-Shot (3-Shot) est la plus efficace (ROUGE-L = 0.190). Le modèle utilise ces exemples pour mieux comprendre le format de réponse détaillée attendu, ce qui est essentiel pour les questions d'explication complexes.

### 2.2. Impact des Hyperparamètres de Génération

### a) Impact de la Température (`temperature`)

La température contrôle l'aléatoire de la génération : plus elle est basse, plus le résultat est déterministe.

![Figure 4 : Performance de l'hyperparamètre temperature](img/perf_temp.png)

**Conclusion :** La **basse température (T=0.2)** est optimale. Pour garantir la précision factuelle dans ce domaine, le *sampling* doit être minimal. La performance chute drastiquement lorsque la température augmente vers 1.0, confirmant que l'aléatoire nuit à la véracité.

#### b) Impact de Top-K (`top_k`)

Top-K limite l'échantillonnage aux *K* jetons les plus probables.

![Figure 2 : Performance de l'hyperparamètre top_k](img/top_k_graph.png)

**Conclusion :** Le réglage de **Top-K à 50 ou 20** améliore très légèrement le score par rapport à le désactiver (K=0). Cela aide à filtrer les jetons marginaux sans compromettre l'élaboration de la réponse.

#### c) Impact de Top-P (`top_p`)

Top-P limite l'échantillonnage à la plus petite masse de probabilité p.

![Figure 3 : Performance de l'hyperparamètre top_p](img/top_p_graph.png)

**Conclusion :** **Top-P = 0.8 est optimal.** Un sampling légèrement plus strict permet d'éliminer la "longue traîne" de jetons peu probables, améliorant la cohérence de la réponse.

---

## 3. Conclusion

Cette étude comparative a permis d'identifier les configurations optimales pour maximiser la qualité des réponses générées par le modèle **FLAN-T5-XL** sur des questions de nourriture.

### 3.1. Synthèse des Résultats

Les expérimentations menées révèlent que :

1. **L'approche Few-Shot (3-Shot) surpasse significativement le Zero-Shot**, avec un gain de performance d'environ 15% en ROUGE-L. 

2. **Une température basse (0.2) est essentielle** pour préserver l'exactitude factuelle. L'augmentation de l'aléatoire dans la génération compromet rapidement la véracité des informations.

3. **Les techniques de nucleus sampling (Top-P = 0.8) et de filtrage par Top-K (50)** apportent des améliorations marginales mais consistantes en éliminant les jetons de faible probabilité, ce qui renforce la cohérence des réponses.

### 3.2. Configuration Optimale Recommandée

| Paramètre | Valeur Optimale |
| :---: | :---: |
| **Approche** | **3-Shot** |
| **`temperature`** | **0.2** |
| **`top_p`** | **0.8** |
| **`top_k`** | **50** |


### 3.3. Implications Pratiques

Ces résultats démontrent l'importance d'une configuration rigoureuse des hyperparamètres pour des tâches de questions-réponses factuelles. Si on veux des résultats précis, on doit configurer correctement nos modèles.


