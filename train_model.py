import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# 1. Thư mục dataset
train_dir = "dataset"

# 2. Data augmentation
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

train_gen = datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),
    batch_size=16,
    subset='training'
)

val_gen = datagen.flow_from_directory(
    train_dir,
    target_size=(224,224),
    batch_size=16,
    subset='validation'
)

# 3. Load MobileNetV2 pre-trained
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
output = Dense(train_gen.num_classes, activation='softmax')(x)

model = Model(inputs=base_model.input, outputs=output)

# 4. Compile model
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 5. Train model
epochs = 10
model.fit(train_gen, validation_data=val_gen, epochs=epochs)

# 6. Lưu model
model.save("plant_model.h5")

# 7. Lưu class names
class_names = list(train_gen.class_indices.keys())
with open("class_names.txt", "w", encoding='utf-8') as f:
    for cls in class_names:
        f.write(f"{cls}\n")

print("✅ Train xong, model lưu: plant_model.h5 và class_names.txt")
