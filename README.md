# Deep Learning Portfolio — Multi-Task Models & Streamlit Deployment

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow%20%2F%20Keras-Deep%20Learning-orange?logo=tensorflow&logoColor=white)
[![Streamlit App](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)](https://deploiementdeeplearning-mouhamadou-lamine-diouf.streamlit.app/)
![License](https://img.shields.io/badge/License-MIT-green)

Ce dépôt regroupe **5 projets de Deep Learning** couvrant des problématiques variées : **régression tabulaire**, **classification binaire**, **classification d'images multi-classes (CNN)** et **détection médicale par *Transfer Learning***. 

Pour chaque notebook, plusieurs architectures ou configurations ont été entraînées et évaluées. **Le meilleur modèle de chaque projet a été sauvegardé et déployé au sein d'une application web interactive avec Streamlit.**

---

## Application Déployée (Streamlit)

Accédez directement à l'application interactive regroupant les 5 meilleurs modèles :

**[Lancer l'application Streamlit](https://deploiementdeeplearning-mouhamadou-lamine-diouf.streamlit.app/)**

---

## Vue d'ensemble des Notebooks

| # | Notebook | Type de tâche | Architectures / Modèles comparés | Modèle déployé |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `DNN_on_Student_Performance_data.ipynb` | **Régression** | Réseau de neurones profond (DNN) | Meilleur DNN |
| 2 | `DNN_on_Bank_data (1).ipynb` | **Classification** | Réseau de neurones profond (DNN) | Meilleur DNN |
| 3 | `Image_classification_cnn_cifar10 (1).ipynb` | **Vision par ordinateur** | CNN (Convolutional Neural Network) | Meilleur CNN |
| 4 | `Baseline_Model_vs_VGG16_vs_DenseNet121_Pneumonia_Detection.ipynb` | **Imagerie médicale** | Baseline CNN vs **VGG16** vs **DenseNet121** | Meilleur modèle |
| 5 | `Baseline_Model_vs_VGG16_vs_DenseNet121_Tuberculosis_Detection.ipynb` | **Imagerie médicale** | Baseline CNN vs **VGG16** vs **DenseNet121** | Meilleur modèle |

---

## Détails des Projets

### 1. Prédiction des Performances Étudiantes (`DNN_on_Student_Performance_data.ipynb`)
* **Objectif** : Prédire les performances académiques des étudiants à partir de données tabulaires.
* **Approche** : Prétraitement des données, entraînement et optimisation d'un réseau de neurones dense (DNN) pour une tâche de régression.
* **Déploiement** : Le modèle obtenant la meilleure performance est intégré dans [l'application Streamlit](https://deploiementdeeplearning-mouhamadou-lamine-diouf.streamlit.app/) pour effectuer des prédictions en temps réel.

### 2. Classification sur Données Bancaires (`DNN_on_Bank_data (1).ipynb`)
* **Objectif** : Réaliser une tâche de classification à partir de caractéristiques bancaires/clients.
* **Approche** : Nettoyage et encodage des données, suivi de l'entraînement et de l'évaluation d'un modèle DNN.
* **Déploiement** : Le meilleur modèle de classification est exposé via l'interface Streamlit.

### 3. Classification d'Images CIFAR-10 (`Image_classification_cnn_cifar10 (1).ipynb`)
* **Objectif** : Classer des images couleur parmi les 10 catégories du jeu de données **CIFAR-10**.
* **Approche** : Conception et entraînement d'un réseau de neurones convolutif (CNN) avec normalisation et évaluation sur le jeu de test.
* **Déploiement** : Importation d'une image sur Streamlit pour obtenir la classe prédite et les probabilités associées.

### 4. Détection de la Pneumonie (`Baseline_Model_vs_VGG16_vs_DenseNet121_Pneumonia_Detection.ipynb`)
* **Objectif** : Détecter la présence de pneumonie à partir de radiographies thoraciques (*Chest X-Rays*).
* **Approche** : Étude comparative entre un modèle **Baseline** et deux architectures pré-entraînées par *Transfer Learning* (**VGG16** et **DenseNet121**).
* **Déploiement** : Le modèle présentant les meilleures métriques de diagnostic est déployé sur Streamlit.

### 5. Détection de la Tuberculose (`Baseline_Model_vs_VGG16_vs_DenseNet121_Tuberculosis_Detection.ipynb`)
* **Objectif** : Identifier les cas de tuberculose à partir de radiographies thoraciques (*Chest X-Rays*).
* **Approche** : Comparaison rigoureuse entre un modèle **Baseline**, **VGG16** et **DenseNet121** (*Transfer Learning*).
* **Déploiement** : Le modèle le plus performant est intégré dans Streamlit pour permettre l'inférence à partir d'une radiographie importée par l'utilisateur.

---

## Architecture du dépôt

```text
├── backup_models/           # Sauvegardes / archives de modèles
├── models/                  # Meilleurs modèles actifs chargés par l'application
├── notebooks/
│   ├── Baseline_Model_vs_VGG16_vs_DenseNet121_Pneumonia_Detection.ipynb
│   ├── Baseline_Model_vs_VGG16_vs_DenseNet121_Tuberculosis_Detection.ipynb
│   ├── DNN_on_Bank_data (1).ipynb
│   ├── DNN_on_Student_Performance_data.ipynb
│   └── Image_classification_cnn_cifar10 (1).ipynb
├── views/                   # Pages / vues de l'interface multipage Streamlit
├── .gitignore               # Fichiers et dossiers ignorés par Git
├── app.py                   # Point d'entrée principal de l'application Streamlit
├── requirements.txt         # Dépendances Python
└── style.py                 # Thème, CSS et charte graphique Streamlit
├── models/                  # Meilleurs modèles sauvegardés (.h5 / .keras)
├── app.py                   # Application principale Streamlit
├── requirements.txt         # Dépendances Python
└── README.md                # Documentation du projet
