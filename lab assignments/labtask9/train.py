
"""
train.py - Train a CNN to classify Cats vs Dogs (150x150 images)

This script supports two dataset download options:
1) TensorFlow Datasets (easy, no external credentials) - uses 'cats_vs_dogs'
2) Kaggle Dogs vs Cats (if you prefer using Kaggle and have API creds)

It will:
 - prepare a dataset directory with 500 cat and 500 dog images (if available)
 - build a CNN (Keras)
 - train for 10-20 epochs
 - plot training/validation accuracy & loss
 - show a confusion matrix on test set
 - predict a single image and print "This image is a CAT" or "This image is a DOG"

Usage:
    python train.py --source tfds
    python train.py --source kaggle --kaggle-dataset "username/dataset"  # if using kaggle

Requires:
    tensorflow, matplotlib, scikit-learn, tensorflow-datasets (if using tfds)
"""

import argparse
import os
import shutil
import random
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report
import itertools

# ---------- Utilities ----------
def build_simple_cnn(input_shape=(150,150,3), num_classes=2):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(64, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),
        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D(2,2),
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

def plot_history(history, out_dir):
    acc = history.history.get('accuracy', history.history.get('acc'))
    val_acc = history.history.get('val_accuracy', history.history.get('val_acc'))
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(10,4))
    plt.subplot(1,2,1)
    plt.plot(epochs, acc, 'bo-', label='Training acc')
    plt.plot(epochs, val_acc, 'ro-', label='Validation acc')
    plt.title('Training and validation accuracy')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(epochs, loss, 'bo-', label='Training loss')
    plt.plot(epochs, val_loss, 'ro-', label='Validation loss')
    plt.title('Training and validation loss')
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'training_history.png'))
    plt.close()

def plot_confusion_matrix(cm, classes, out_path, normalize=False, title='Confusion matrix'):
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    plt.figure(figsize=(6,6))
    plt.imshow(cm, interpolation='nearest')
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j], fmt),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# ---------- Dataset preparation using TensorFlow Datasets ----------
def prepare_dataset_tfds(target_dir, cats_count=500, dogs_count=500, img_size=(150,150)):
    """
    Downloads the 'cats_vs_dogs' dataset via tensorflow_datasets and saves a subset
    of cats_count and dogs_count images into target_dir/cats and target_dir/dogs.
    """
    import tensorflow_datasets as tfds
    ds, info = tfds.load('cats_vs_dogs', with_info=True, as_supervised=True)
    train_ds = ds['train']  # single split that contains both cats and dogs

    cats_path = Path(target_dir) / 'cats'
    dogs_path = Path(target_dir) / 'dogs'
    cats_path.mkdir(parents=True, exist_ok=True)
    dogs_path.mkdir(parents=True, exist_ok=True)

    cat_saved = 0
    dog_saved = 0
    for image, label in tfds.as_numpy(train_ds):
        if cat_saved >= cats_count and dog_saved >= dogs_count:
            break
        # label: 0 = cat, 1 = dog (as per tfds dataset)
        target_folder = cats_path if label == 0 else dogs_path
        count = cat_saved if label == 0 else dog_saved
        if (label == 0 and cat_saved < cats_count) or (label == 1 and dog_saved < dogs_count):
            # save image
            from PIL import Image
            img = Image.fromarray(image)
            # resize to target size
            img = img.resize(img_size)
            fname = target_folder / f"{'cat' if label==0 else 'dog'}_{count+1}.jpg"
            img.save(fname)
            if label == 0:
                cat_saved += 1
            else:
                dog_saved += 1
    print(f"Saved {cat_saved} cats and {dog_saved} dogs to {target_dir}")

# ---------- Main ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', choices=['tfds','kaggle'], default='tfds',
                        help='Where to get the dataset from. use "tfds" (tensorflow_datasets) or "kaggle".')
    parser.add_argument('--dataset-dir', default='dataset', help='Output dataset directory (dataset/cats & dataset/dogs)')
    parser.add_argument('--epochs', type=int, default=12, help='Number of epochs to train (10-20 recommended)')
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--kaggle-dataset', default='', help='If using kaggle source, supply kaggle dataset path (owner/dataset)')
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if args.source == 'tfds':
        print("Preparing dataset via TensorFlow Datasets (tfds)...")
        prepare_dataset_tfds(dataset_dir, cats_count=500, dogs_count=500)
    else:
        print("Kaggle source selected. Please download and arrange your dataset as:")
        print("dataset/cats/*.jpg  and dataset/dogs/*.jpg")
        print("You can use the Kaggle API locally to download the 'dogs-vs-cats' dataset and extract it.")
        return

    # Now build ImageDataGenerators
    IMG_SIZE = (150,150)
    train_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2,
                                       rotation_range=20, width_shift_range=0.1,
                                       height_shift_range=0.1, shear_range=0.1,
                                       zoom_range=0.1, horizontal_flip=True, fill_mode='nearest')

    train_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=IMG_SIZE,
        batch_size=args.batch_size,
        class_mode='binary',
        subset='training',
        shuffle=True
    )
    validation_generator = train_datagen.flow_from_directory(
        dataset_dir,
        target_size=IMG_SIZE,
        batch_size=args.batch_size,
        class_mode='binary',
        subset='validation',
        shuffle=False
    )

    model = build_simple_cnn(input_shape=IMG_SIZE+(3,), num_classes=2)
    model.summary()

    history = model.fit(
        train_generator,
        epochs=args.epochs,
        validation_data=validation_generator
    )

    # Create output folder
    out_dir = Path('output')
    out_dir.mkdir(exist_ok=True)

    plot_history(history, out_dir)

    # Evaluate on validation set and compute confusion matrix
    validation_generator.reset()
    y_pred_prob = model.predict(validation_generator)
    y_pred = (y_pred_prob[:,1] > 0.5).astype(int)
    y_true = validation_generator.classes

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, classes=list(validation_generator.class_indices.keys()),
                          out_path=out_dir/'confusion_matrix.png', normalize=False)

    print(classification_report(y_true, y_pred, target_names=list(validation_generator.class_indices.keys())))

    # Save model
    model.save(out_dir/'cats_dogs_cnn.h5')
    print("Model saved to", out_dir/'cats_dogs_cnn.h5')

    # Predict a single test image (take first from validation set)
    sample_dir = Path(dataset_dir) / random.choice(['cats','dogs'])
    sample_files = list(sample_dir.glob('*.jpg'))
    if sample_files:
        sample = sample_files[0]
        from tensorflow.keras.preprocessing import image
        img = image.load_img(sample, target_size=IMG_SIZE)
        x = image.img_to_array(img) / 255.0
        x = np.expand_dims(x, axis=0)
        pred = model.predict(x)[0]
        # pred is [prob_class0, prob_class1] because of softmax with 2 units earlier
        # but we trained with sparse_categorical_crossentropy so labels were 0/1
        label_index = np.argmax(pred)
        label_name = list(train_generator.class_indices.keys())[label_index]
        if label_name.lower().startswith('cat'):
            print("This image is a CAT")
        else:
            print("This image is a DOG")
        print("Sample image:", sample)
    else:
        print("No sample images found to run single prediction. Place at least one image in dataset/*/*.jpg")

if __name__ == '__main__':
    main()
