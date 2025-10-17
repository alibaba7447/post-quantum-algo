# Post-Quantum Algo

## Description

Ce dépôt contient une implémentation d'un modèle d'apprentissage automatique **hybride quantique-classique** pour la classification d'images Fashion-MNIST. Le modèle combine un circuit quantique pour l'extraction de caractéristiques avec un réseau de neurones classique basé sur l'architecture Transformer pour la classification finale.

## Architecture

Le modèle hybride se compose de deux parties principales :

### 1. Composant Quantique : Feature Map
- **Circuit quantique** : 3 qubits avec 2 répétitions de rotations RY et portes CNOT en échelle
- **Intrication** : Les portes CNOT créent de l'intrication entre les qubits pour capturer des corrélations complexes
- **Encodage** : Les données d'entrée classiques sont encodées dans un état quantique de dimension supérieure (2³ = 8 dimensions)

### 2. Composant Classique : Mini-Transformer
- **Mécanisme d'attention** : Auto-attention à une tête pour peser l'importance des différentes composantes du vecteur d'état quantique
- **Classification** : Couches denses pour la classification finale en 10 classes Fashion-MNIST

## Caractéristiques

- **Seed temporel unique** : Chaque exécution utilise une graine aléatoire basée sur l'horodatage actuel pour garantir l'unicité
- **Simulation quantique** : Utilise le simulateur de vecteur d'état de Qiskit pour des conditions idéales
- **Visualisation** : Intégration TensorBoard pour suivre l'entraînement
- **Sauvegarde du modèle** : Le modèle entraîné est sauvegardé au format HDF5

## Prérequis

```bash
pip install tensorflow qiskit matplotlib numpy
```

## Utilisation

```bash
python hybrid_quantum_classifier.py
```

Le script va :
1. Charger le dataset Fashion-MNIST
2. Construire le modèle hybride quantique-classique
3. Entraîner le modèle sur 1500 échantillons
4. Évaluer sur 200 échantillons de test
5. Sauvegarder le modèle entraîné

## Résultats

Le modèle utilise seulement **3 pixels binarisés** de chaque image, ce qui est une simplification extrême. L'objectif principal est de démontrer l'architecture hybride plutôt que d'atteindre une précision maximale.

## Limitations

- **Dépendances obsolètes** : Utilise `qiskit.opflow` qui est déprécié dans les versions récentes de Qiskit
- **Simplification des données** : Seulement 3 pixels binarisés sont utilisés
- **Simulation uniquement** : Entraîné sur simulateur, pas sur un véritable processeur quantique

## Améliorations futures

- Migrer vers les primitifs Qiskit modernes (`Estimator`, `Sampler`)
- Utiliser plus de pixels ou des techniques de réduction dimensionnelle plus sophistiquées
- Tester sur un véritable processeur quantique via IBM Quantum
- Implémenter des techniques de mitigation d'erreurs pour le matériel quantique réel

## Licence

MIT

## Auteur

Développé comme projet de recherche en informatique quantique et apprentissage automatique.

