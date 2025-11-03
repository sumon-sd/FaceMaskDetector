import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Input
from tensorflow.keras.optimizers import Adam
from PIL import Image

# -----------------------------
# 1️⃣ Dataset path
# -----------------------------
dataset_dir = './'  # current folder (facemask1/)
folders = ['with_mask', 'without_mask']

# ✅ Convert all images to RGB to avoid palette / transparency issues
for folder in folders:
    folder_path = os.path.join(dataset_dir, folder)
    for f in os.listdir(folder_path):
        path = os.path.join(folder_path, f)
        try:
            img = Image.open(path).convert('RGB')
            img.save(path)
        except Exception as e:
            print("Error converting:", path, e)

# -----------------------------
# 2️⃣ Data augmentation
# -----------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,            # normalization
    validation_split=0.2,      # 20% validation
    rotation_range=20,
    zoom_range=0.15,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    horizontal_flip=True,
    fill_mode="nearest"
)

# Training generator
train_generator = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='binary',
    subset='training',
    classes=folders        # Force exactly 2 classes
)

# Validation generator
val_generator = train_datagen.flow_from_directory(
    dataset_dir,
    target_size=(128,128),
    batch_size=32,
    class_mode='binary',
    subset='validation',
    classes=folders        # Force exactly 2 classes
)

# -----------------------------
# 3️⃣ Build CNN model
# -----------------------------
model = Sequential([
    Input(shape=(128,128,3)),
    Conv2D(32, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(1, activation='sigmoid')   # binary classification
])

# Compile
model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

# -----------------------------
# 4️⃣ Train model
# -----------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10
)

# -----------------------------
# 5️⃣ Save model
# -----------------------------
os.makedirs('model', exist_ok=True)
model.save('model/mask_detector.h5')
print("✅ Training complete and model saved!")
