# TP3 - Réseaux de Neurones Convolutifs et Vision par Ordinateur

## Description
Implémentation d'architectures CNN pour la classification d'images sur le dataset CIFAR-10. Ce travail pratique inclut :
- Un CNN classique avec 3 couches convolutionnelles
- Un mini-ResNet avec blocs résiduels
- Analyse comparative des performances
- Concepts avancés : segmentation, détection, style transfer

## Résultats
- **CNN de base** : 74.88% accuracy sur le test set
- **Mini-ResNet** : 47.50% accuracy validation (5 epochs)
- **Graphiques** : Courbes d'apprentissage et exemples de prédictions

## Installation
```bash
# Cloner le dépôt
git clone https://github.com/VOTRE_USERNAME/TP3_DL_5GI.git
cd TP3_DL_5GI

# Installer les dépendances
pip install -r requirements.txt