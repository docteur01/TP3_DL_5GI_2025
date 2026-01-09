import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt

import mlflow
from datetime import datetime
from PIL import Image
import requests
from io import BytesIO

# !pip install mlflow # Install mlflow if not already installed

# ============================================
# PARTIE 1 : CHARGEMENT ET PRÉPARATION DES DONNÉES CIFAR-10
# ============================================

print("=" * 60)
print("PARTIE 1 : Chargement et préparation des données CIFAR-10")
print("=" * 60)

# Chargement du dataset CIFAR-10
(x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()

# Définition des constantes
NUM_CLASSES = 10
INPUT_SHAPE = x_train.shape[1:]  # (32, 32, 3)

# Normalisation des valeurs de pixels entre 0 et 1
x_train = x_train.astype('float32') / 255.0
x_test = x_test.astype('float32') / 255.0

# Conversion des labels en one-hot encoding
y_train_onehot = keras.utils.to_categorical(y_train, num_classes=NUM_CLASSES)
y_test_onehot = keras.utils.to_categorical(y_test, num_classes=NUM_CLASSES)

# Affichage des informations sur les données
print(f"Forme des données d'entraînement (x_train) : {x_train.shape}")
print(f"Forme des labels d'entraînement originaux (y_train) : {y_train.shape}")
print(f"Forme des labels d'entraînement en one-hot (y_train_onehot) : {y_train_onehot.shape}")
print(f"Nombre de classes : {NUM_CLASSES}")
print(f"Forme d'entrée des images : {INPUT_SHAPE}")

# Liste des noms de classes pour CIFAR-10 (utilisée pour les visualisations)
class_names = ['avion', 'voiture', 'oiseau', 'chat', 'cerf',
               'chien', 'grenouille', 'cheval', 'bateau', 'camion']

# ============================================
# PARTIE 2 : IMPLÉMENTATION CNN BASIQUE
# ============================================

print("\n" + "=" * 60)
print("PARTIE 2 : Implémentation d'une architecture CNN basique")
print("=" * 60)

def build_basic_cnn(input_shape, num_classes):
    """
    Construit une architecture CNN simple avec des couches convolutionnelles,
    pooling et denses pour la classification d'images.
    """
    model = keras.Sequential([
        # Couche convolutionnelle 1 : 32 filtres, kernel 3x3, activation ReLU
        keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                            input_shape=input_shape),
        # Couche de pooling 1 : Max Pooling 2x2 pour réduction dimensionnelle
        keras.layers.MaxPooling2D(pool_size=(2, 2)),

        # Couche convolutionnelle 2 : 64 filtres, kernel 3x3, activation ReLU
        keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        # Couche de pooling 2 : Max Pooling 2x2
        keras.layers.MaxPooling2D(pool_size=(2, 2)),

        # Transition vers les couches denses : Aplatissement des features
        keras.layers.Flatten(),

        # Couche dense 1 : 512 unités, activation ReLU
        keras.layers.Dense(512, activation='relu'),

        # Couche de sortie : softmax pour classification multi-classe
        keras.layers.Dense(num_classes, activation='softmax')
    ])

    return model

# Construction et compilation du modèle CNN basique
model_basic = build_basic_cnn(INPUT_SHAPE, NUM_CLASSES)
model_basic.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Affichage du résumé de l'architecture du modèle
model_basic.summary()

# ============================================
# ENTRAÎNEMENT ET ÉVALUATION DU CNN BASIQUE
# ============================================

# Configuration MLflow pour le tracking (bonne pratique d'ingénierie)
mlflow.set_tracking_uri("file:///tmp/mlruns")  # URI local pour Colab
mlflow.set_experiment("TP3_CNN_Basic")

with mlflow.start_run(run_name=f"Basic_CNN_{datetime.now().strftime('%Y%m%d_%H%M')}"):
    # Log des paramètres
    mlflow.log_param("input_shape", str(INPUT_SHAPE))
    mlflow.log_param("num_classes", NUM_CLASSES)
    mlflow.log_param("optimizer", "adam")
    mlflow.log_param("batch_size", 64)
    mlflow.log_param("epochs", 10)

    # Entraînement du modèle avec validation
    print("\nDébut de l'entraînement du CNN basique...")
    history_basic = model_basic.fit(
        x_train, y_train_onehot,
        batch_size=64,
        epochs=10,
        validation_split=0.1,  # 10% des données d'entraînement pour validation
        verbose=1
    )

    # Log des métriques par epoch
    for epoch in range(len(history_basic.history['loss'])):
        mlflow.log_metric("train_loss", history_basic.history['loss'][epoch], step=epoch)
        mlflow.log_metric("val_loss", history_basic.history['val_loss'][epoch], step=epoch)
        mlflow.log_metric("train_accuracy", history_basic.history['accuracy'][epoch], step=epoch)
        mlflow.log_metric("val_accuracy", history_basic.history['val_accuracy'][epoch], step=epoch)

    # Évaluation sur l'ensemble de test
    print("\nÉvaluation sur l'ensemble de test...")
    test_loss, test_acc = model_basic.evaluate(x_test, y_test_onehot, verbose=0)
    print(f"Précision sur test : {test_acc:.4f}")
    print(f"Perte sur test : {test_loss:.4f}")

    # Log des métriques finales
    mlflow.log_metric("test_loss", test_loss)
    mlflow.log_metric("test_accuracy", test_acc)

    # Log du modèle
    mlflow.keras.log_model(model_basic, "basic_cnn_model")

# ============================================
# PARTIE 3 : INTRODUCTION AUX BLOCS RÉSIDUELS (RESNETS)
# ============================================

print("\n" + "=" * 60)
print("PARTIE 3 : Introduction aux blocs résiduels (ResNets)")
print("=" * 60)

def residual_block(x, filters, kernel_size=(3, 3), stride=1):
    """
    Implémente un bloc résiduel simplifié avec connexion skip pour faciliter
    l'entraînement de réseaux profonds.
    """
    # Chemin principal (convolutions)
    y = keras.layers.Conv2D(filters, kernel_size, strides=stride,
                            padding='same', activation='relu')(x)
    y = keras.layers.Conv2D(filters, kernel_size, padding='same')(y)

    # Connexion skip : Ajustement si nécessaire (stride ou nombre de filtres différent)
    if stride > 1 or x.shape[-1] != filters:
        x = keras.layers.Conv2D(filters, (1, 1), strides=stride, padding='same')(x)

    # Addition du chemin skip au chemin principal
    z = keras.layers.Add()([x, y])
    z = keras.layers.Activation('relu')(z)

    return z

# Construction d'une architecture simple avec 3 blocs résiduels consécutifs
print("\nConstruction d'une architecture avec blocs résiduels...")
input_layer = keras.Input(shape=INPUT_SHAPE)
x = residual_block(input_layer, 32)
x = residual_block(x, 64, stride=2)
x = residual_block(x, 64)
x = keras.layers.GlobalAveragePooling2D()(x)
outputs = keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)

model_resnet = keras.Model(inputs=input_layer, outputs=outputs)
model_resnet.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# Affichage du résumé de l'architecture ResNet simplifiée
model_resnet.summary()

# ============================================
# ENTRAÎNEMENT ET ÉVALUATION DU MODÈLE RESNET
# ============================================

mlflow.set_experiment("TP3_ResNet_Simple")

with mlflow.start_run(run_name=f"ResNet_Simple_{datetime.now().strftime('%Y%m%d_%H%M')}"):
    # Log des paramètres
    mlflow.log_param("input_shape", str(INPUT_SHAPE))
    mlflow.log_param("num_classes", NUM_CLASSES)
    mlflow.log_param("optimizer", "adam")
    mlflow.log_param("batch_size", 64)
    mlflow.log_param("epochs", 10)

    # Entraînement du modèle ResNet (sur sous-ensemble pour accélérer)
    print("\nDébut de l'entraînement du modèle ResNet simplifié...")
    history_resnet = model_resnet.fit(
        x_train, y_train_onehot,
        batch_size=64,
        epochs=10,
        validation_split=0.1,
        verbose=1
    )

    # Log des métriques par epoch
    for epoch in range(len(history_resnet.history['loss'])):
        mlflow.log_metric("train_loss", history_resnet.history['loss'][epoch], step=epoch)
        mlflow.log_metric("val_loss", history_resnet.history['val_loss'][epoch], step=epoch)
        mlflow.log_metric("train_accuracy", history_resnet.history['accuracy'][epoch], step=epoch)
        mlflow.log_metric("val_accuracy", history_resnet.history['val_accuracy'][epoch], step=epoch)

    # Évaluation sur l'ensemble de test
    print("\nÉvaluation sur l'ensemble de test...")
    test_loss_resnet, test_acc_resnet = model_resnet.evaluate(x_test, y_test_onehot, verbose=0)
    print(f"Précision sur test (ResNet) : {test_acc_resnet:.4f}")
    print(f"Perte sur test (ResNet) : {test_loss_resnet:.4f}")

    # Log des métriques finales
    mlflow.log_metric("test_loss", test_loss_resnet)
    mlflow.log_metric("test_accuracy", test_acc_resnet)

    # Log du modèle
    mlflow.keras.log_model(model_resnet, "resnet_model")

# ============================================
# VISUALISATION DES HISTORIQUES D'ENTRAÎNEMENT
# ============================================

def plot_training_history(history, title, filename):
    """
    Visualise l'évolution de l'accuracy et de la loss pendant l'entraînement,
    et sauvegarde le graphique pour le rapport.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Graphique de l'accuracy
    ax1.plot(history.history['accuracy'], label='Entraînement')
    ax1.plot(history.history['val_accuracy'], label='Validation')
    ax1.set_title(f'{title} - Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend()
    ax1.grid(True)

    # Graphique de la loss
    ax2.plot(history.history['loss'], label='Entraînement')
    ax2.plot(history.history['val_loss'], label='Validation')
    ax2.set_title(f'{title} - Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    mlflow.log_artifact(filename)  # Log dans MLflow

# Visualisation des historiques
plot_training_history(history_basic, "CNN Basique", "cnn_basic_history.png")
plot_training_history(history_resnet, "ResNet Simplifié", "resnet_history.png")

# ============================================
# VISUALISATION DES PRÉDICTIONS
# ============================================

def visualize_predictions(model, x_data, y_data, num_images=10, filename='predictions.png'):
    """
    Visualise un échantillon de prédictions du modèle avec les labels vrais et prédits.
    """
    predictions = model.predict(x_data[:num_images])
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = np.argmax(y_data[:num_images], axis=1)

    plt.figure(figsize=(15, 5))
    for i in range(num_images):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_data[i])
        plt.title(f"Vrai : {class_names[true_classes[i]]}\nPrédit : {class_names[predicted_classes[i]]}")
        plt.axis('off')

    plt.tight_layout()
    plt.savefig(filename)
    plt.show()
    mlflow.log_artifact(filename)  # Log dans MLflow

# Visualisation des prédictions sur le test set
print("\nVisualisation d'un échantillon de prédictions...")
visualize_predictions(model_resnet, x_test, y_test_onehot)

# ============================================
# PARTIE 4 : APPLICATIONS AVANCÉES - NEURAL STYLE TRANSFER
# ============================================

print("\n" + "=" * 60)
print("PARTIE 4 : Neural Style Transfer")
print("=" * 60)

# Fonction pour charger et prétraiter une image depuis une URL
def load_and_preprocess_image(url, target_size=(224, 224)):
    """
    Charge une image depuis une URL et la prétraite pour VGG16.
    """
    response = requests.get(url)
    img = Image.open(BytesIO(response.content)).resize(target_size)
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = keras.applications.vgg16.preprocess_input(img_array)
    return img_array

# Chargement d'images exemple (content et style)
content_url = "https://upload.wikimedia.org/wikipedia/commons/thumb/e/ea/Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg/1280px-Van_Gogh_-_Starry_Night_-_Google_Art_Project.jpg"  # Exemple style
style_url = "https://upload.wikimedia.org/wikipedia/commons/0/00/Tuebingen_Neckarfront.jpg"  # Exemple content

content_image = load_and_preprocess_image(content_url)
style_image = load_and_preprocess_image(style_url)

# Chargement du modèle VGG16 pré-entraîné (sans les couches fully connected)
vgg = keras.applications.VGG16(include_top=False, weights='imagenet')
vgg.trainable = False  # Figer les poids pour l'extraction de features

# Définition des couches pour content et style
content_layers = ['block5_conv2']
style_layers = ['block1_conv1', 'block2_conv1', 'block3_conv1', 'block4_conv1', 'block5_conv1']

# Création du modèle extracteur
def create_extractor(model, style_layers, content_layers):
    """
    Crée un modèle qui extrait les activations des couches spécifiées pour content et style.
    """
    outputs = [model.get_layer(name).output for name in style_layers + content_layers]
    return keras.Model(inputs=model.input, outputs=outputs)

extractor = create_extractor(vgg, style_layers, content_layers)

# Fonction pour calculer la matrice de Gram (pour style loss)
def gram_matrix(input_tensor):
    """
    Calcule la matrice de Gram pour capturer le style (corrélations entre features).
    """
    result = tf.linalg.einsum('bijc,bijd->bcd', input_tensor, input_tensor)
    input_shape = tf.shape(input_tensor)
    num_locations = tf.cast(input_shape[1] * input_shape[2], tf.float32)
    return result / num_locations

# Définition des losses
def style_content_loss(outputs, style_targets, content_targets):
    """
    Calcule la perte totale : content loss + style loss.
    """
    style_outputs = outputs[:len(style_layers)]
    content_outputs = outputs[len(style_layers):]

    # Style loss
    style_loss = tf.add_n([tf.reduce_mean((gram_matrix(style_outputs[i]) - gram_matrix(style_targets[i]))**2)
                           for i in range(len(style_layers))])
    style_loss *= 1 / len(style_layers)

    # Content loss
    content_loss = tf.add_n([tf.reduce_mean((content_outputs[i] - content_targets[i])**2)
                             for i in range(len(content_layers))])
    content_loss *= 1 / len(content_layers)

    return content_loss + style_loss  # Poids égaux pour simplicité

# Génération des targets
style_targets = extractor(style_image)['outputs'][:len(style_layers)]
content_targets = extractor(content_image)['outputs'][len(style_layers):]

# Image cible à optimiser (initialisée avec le content)
target_image = tf.Variable(content_image)

# Optimiseur
optimizer = tf.optimizers.Adam(learning_rate=0.001)

# Boucle d'optimisation simple (pour démonstration, 100 itérations)
@tf.function()
def train_step():
    with tf.GradientTape() as tape:
        outputs = extractor(target_image)
        loss = style_content_loss(outputs, style_targets, content_targets)
    grad = tape.gradient(loss, target_image)
    optimizer.apply_gradients([(grad, target_image)])
    target_image.assign(tf.clip_by_value(target_image, clip_value_min=0.0, clip_value_max=1.0))

print("\nDémarrage du style transfer (optimisation simple)...")
for n in range(100):
    train_step()
    if n % 20 == 0:
        print(f"Itération {n}/100")

# Affichage du résultat
result_img = target_image.numpy()[0]
plt.imshow(result_img)
plt.title("Image générée après style transfer")
plt.axis('off')
plt.savefig('style_transfer_result.png')
plt.show()
mlflow.log_artifact('style_transfer_result.png')

# ============================================
# RÉPONSES AUX QUESTIONS THÉORIQUES
# ============================================

print("\n" + "=" * 60)
print("RÉPONSES AUX QUESTIONS THÉORIQUES DU TP")
print("=" * 60)

print("""
1.1 CONCEPTS THÉORIQUES :

- Convolution (*) :
  Rôle du filtre (kernel) : Appliquer une opération locale pour extraire des features comme les bords ou textures.
  Stride : Contrôle le pas de déplacement du kernel, influençant la taille de sortie et la réduction dimensionnelle.
  Objectif principal : Apprendre des représentations hiérarchiques des features spatiales tout en réduisant les paramètres comparé aux couches fully connected.

- Pooling :
  Types principaux : Max Pooling (sélectionne la valeur max pour préserver les features saillantes) et Average Pooling (calcule la moyenne pour lisser).
  Rôle : Réduire la dimensionalité, introduire de l'invariance aux translations mineures, et extraire des features robustes.

- De l'image à la classification :
  Les features spatiales (cartes d'activation 3D) sont aplaties en vecteur 1D via Flatten, puis passées aux couches Dense pour la décision finale.

- Residual Networks (ResNets) :
  Problème résolu : Vanishing/exploding gradients dans les réseaux très profonds.
  Avantage des skip connections : Permettre au réseau d'apprendre des mappings identité, facilitant le flux du gradient et l'entraînement de architectures profondes.

3.1 APPLICATIONS AVANCÉES :

- Segmentation d'images (U-Net) :
  Output : Un tenseur de même taille que l'entrée, avec une classe par pixel (masque de segmentation).
  Rôle des upsampling : Reconstruire la résolution originale dans le décodeur, en combinant avec les skips pour préserver les détails fins.

- Détection d'objets :
  Bounding boxes : Prédiction de coordonnées (x, y, largeur, hauteur) pour localiser les objets.
  Comment : Le CNN prédit à la fois la classe et les boîtes (ex. via YOLO : grille de prédictions incluant probabilité, classe et box coords).

3.2 NEURAL STYLE TRANSFER :

- Rôle des losses :
  Content loss : Minimise la différence de features hautes (structure/semantique) entre générée et content.
  Style loss : Minimise la différence de corrélations (Gram matrices) pour capturer textures/couleurs du style.
""")

# ============================================
# CONCLUSION ET SAUVEGARDE
# ============================================

# Sauvegarde des modèles
model_basic.save('basic_cnn_cifar10.h5')
model_resnet.save('resnet_simple_cifar10.h5')

print("\n" + "=" * 60)
print("CONCLUSION DU TP3")
print("=" * 60)
print("Modèles sauvegardés : 'basic_cnn_cifar10.h5' et 'resnet_simple_cifar10.h5'")
print("Graphiques et artefacts loggés dans MLflow pour traçabilité.")
print("TP3 complété avec succès ! Préparez le rapport avec les analyses théoriques.")