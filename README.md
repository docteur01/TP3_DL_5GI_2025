# TP3 - Réseaux de Neurones Convolutifs et Vision par Ordinateur

## Description
Implémentation pratique des concepts de CNN sur le dataset CIFAR-10, conformément au document TP3_DL_5GI_2025_EN.pdf. Le travail inclut :
- Préparation et normalisation des données CIFAR-10
- Un CNN classique avec couches convolutionnelles et pooling
- Un mini-ResNet avec blocs résiduels simplifiés
- Comparaison des performances entre les deux architectures
- Exploration conceptuelle de la segmentation (U-Net), détection d'objets et neural style transfer
- Visualisations des courbes d'apprentissage et exemples de prédictions

## Résultats
- **CNN de base** : Accuracy test ≈ 74.88 %
- **Mini-ResNet** : Accuracy validation ≈ 47.50 % (entraînement limité à 5 epochs sur sous-ensemble pour démonstration rapide)
- Les courbes d'apprentissage montrent une convergence stable pour le CNN basique
- Visualisations : Prédictions qualitatives et image résultante du style transfer

## Installation
```bash
# Cloner le dépôt
git clone https://github.com/docteur01/TP3_DL_5GI_2025.git
cd TP3_DL_5GI_2025

# Installer les dépendances
pip install tensorflow matplotlib mlflow pillow requests