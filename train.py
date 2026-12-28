import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import os
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'aesthetic_classifier.h5')
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# ... rest of your code

# --- CONFIGURATION ---
DATASET_DIR = 'style_dataset'  # Make sure your folder is named this
IMG_SIZE = (224, 224)    # Standard size for MobileNetV2
BATCH_SIZE = 32
EPOCHS = 20              # Maximum epochs (Early Stopping will stop it sooner if needed)
LEARNING_RATE = 0.0001

def build_and_train_model():
    # 1. DATA PREPARATION (The "Anti-Memorization" Step)
    # We use Data Augmentation to create variations of your images on the fly.
    # This forces the model to learn features (texture, color) rather than specific pixels.
    train_datagen = ImageDataGenerator(
        rescale=1./255,             # Normalize pixel values (0-1)
        rotation_range=20,          # Random rotation
        width_shift_range=0.2,      # Random horizontal shift
        height_shift_range=0.2,     # Random vertical shift
        shear_range=0.2,            # Random shear
        zoom_range=0.2,             # Random zoom
        horizontal_flip=True,       # Random horizontal flip
        fill_mode='nearest',        # Fill empty pixels after movement
        validation_split=0.2        # Use 20% of data for validation (testing while training)
    )

    # Load Training Data (80%)
    print("Loading Training Data...")
    train_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='training',
        shuffle=True
    )

    # Load Validation Data (20%) - No augmentation here, just rescaling
    print("Loading Validation Data...")
    validation_generator = train_datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        subset='validation',
        shuffle=False
    )

    # Print class mappings to confirm
    print(f"Classes found: {train_generator.class_indices}")

    # 2. MODEL ARCHITECTURE (Transfer Learning)
    # We use MobileNetV2 (pre-trained on ImageNet) as the base.
    # It already knows how to "see" edges, shapes, and textures.
    base_model = MobileNetV2(weights='imagenet', include_top=False, input_tensor=Input(shape=(224, 224, 3)))

    # Freeze the base model so we don't destroy its pre-learned features initially
    base_model.trainable = False

    # Add our custom layers on top
    x = base_model.output
    x = GlobalAveragePooling2D()(x)     # Condense the features
    x = Dense(128, activation='relu')(x) # Learn complex patterns
    x = Dropout(0.5)(x)                 # RANDOMLY DROP 50% NEURONS (Crucial for preventing memorization)
    predictions = Dense(4, activation='softmax')(x) # 4 Output categories

    model = Model(inputs=base_model.input, outputs=predictions)

    # 3. COMPILATION
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    # 4. CALLBACKS
    # Stop training if validation loss doesn't improve for 3 epochs (prevents overfitting)
    early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    # Save the best model only
    checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)

    # 5. TRAINING
    print("Starting Training...")
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // BATCH_SIZE,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // BATCH_SIZE,
        epochs=EPOCHS,
        callbacks=[early_stopping, checkpoint]
    )

    print("Training finished. Best model saved in models/")

if __name__ == "__main__":
    # Check if dataset directory exists
    if os.path.exists(DATASET_DIR):
        build_and_train_model()
    else:
        print(f"Error: Directory '{DATASET_DIR}' not found. Please create it and add your images.")