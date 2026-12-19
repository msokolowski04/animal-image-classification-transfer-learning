import tensorflow as tf
from tensorflow.keras import Sequential, layers, losses
from tensorflow.keras.applications import MobileNetV2

def build_dense_baseline(input_shape, num_classes):
	model = Sequential([
		layers.Input(shape=input_shape),
		layers.Rescaling(1.0 / 255),
		layers.Resizing(30, 30),
		layers.Flatten(),
		layers.Dense(128, activation="relu"),
		layers.Dense(num_classes),
	])
	return model

def build_cnn(input_shape, num_classes):
	model = Sequential([
		layers.Input(shape=input_shape),
		layers.Rescaling(1.0 / 255),
		layers.Resizing(96, 96),
		layers.RandomFlip("horizontal"),
		layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),

		layers.Conv2D(16, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal'),
		layers.MaxPooling2D(pool_size=2),

		layers.Conv2D(32, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal'),
		layers.MaxPooling2D(pool_size=2),

		layers.Conv2D(64, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal'),
		layers.MaxPooling2D(pool_size=2),

		layers.Conv2D(128, (3, 3), activation='relu', padding='same', kernel_initializer='he_normal'),
		layers.MaxPooling2D(pool_size=2),


		layers.Flatten(),
		layers.Dense(64, activation='relu', kernel_initializer='GlorotNormal'),
		layers.Dropout(0.1),

		layers.Dense(num_classes)
	])
	return model

def build_mobilenetv2(input_shape, num_classes):
	base_model = MobileNetV2(
		input_shape=(96, 96, 3),
		include_top=False,
		weights="imagenet"
	)
	base_model.trainable = False

	model = Sequential([
		layers.Input(shape=input_shape),
		layers.Resizing(96, 96),
		layers.RandomFlip("horizontal"),
		layers.Rescaling(1.0 / 127.5, offset=-1),
		base_model,
		layers.GlobalAveragePooling2D(),
		layers.Dropout(0.03, name="head_dropout"),
		layers.Dense(num_classes)
	])
	return model


def prepare_finetuning(model, last_layers=30):
	finetuned_model = tf.keras.models.clone_model(model)
	finetuned_model.set_weights(model.get_weights())
	finetuned_model.get_layer("head_dropout").rate = 0.1

	base_model = next(
		layer for layer in finetuned_model.layers
		if isinstance(layer, tf.keras.Model)
	)

	if not 1 <= last_layers <= len(base_model.layers):
		raise ValueError("Nieprawidłowa liczba warstw do odblokowania.")

	base_model.trainable = True

	for index, layer in enumerate(base_model.layers):
		layer.trainable = (
			index >= len(base_model.layers) - last_layers
			and not isinstance(layer, layers.BatchNormalization)
		)

	return finetuned_model