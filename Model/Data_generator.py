from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Path settings – update these if your folder names/structure are different
train_dir = 'C:/Projects/SIH_2025/DATA_Splits/train'
val_dir   = 'C:/Projects/SIH_2025/DATA_Splits/val'
test_dir  = 'C:/Projects/SIH_2025/DATA_Splits/test'
img_size = (224, 224)
batch_size = 32

# 1. Set up data augmentation for training data
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.15,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

# 2. Only rescaling for validation and test sets
test_val_datagen = ImageDataGenerator(rescale=1./255)

# 3. Prepare generators; shuffle train and val, not test
train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    shuffle=True
)
val_gen = test_val_datagen.flow_from_directory(
    val_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    shuffle=True
)
test_gen = test_val_datagen.flow_from_directory(
    test_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    shuffle=False  # Keep test order fixed for evaluation
)

print("\n==== Split Summary ====")
print(f"Train samples:      {train_gen.samples}")
print(f"Validation samples: {val_gen.samples}")
print(f"Test samples:       {test_gen.samples}")
print("\nClass indices:", train_gen.class_indices)
