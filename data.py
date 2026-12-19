from pathlib import Path
import numpy as np
import tensorflow as tf

def read_pictures(catalog="Zwierzontka", size=(300, 300)):
	root = Path(catalog)
	if not root.is_dir():
		raise NotADirectoryError(f"Nie znaleziono katalogu: {root}")

	folders = sorted(folder for folder in root.iterdir() if folder.is_dir())

	if not folders:
		raise ValueError(f"Brak podkatalogow z klasami w: {root}")

	class_names = np.array([folder.name for folder in folders])
	images = []
	labels = []
	extensions = {".jpg", ".jpeg", ".png", ".bmp"}

	for label, folder in enumerate(folders):
		image_paths = sorted(
			path
			for path in folder.iterdir()
			if path.is_file() and path.suffix.lower() in extensions
		)

		if not image_paths:
			raise ValueError(f"Brak obrazow w klasie: {folder.name}")

		for path in image_paths:
			image = tf.keras.utils.load_img(
				path,
				color_mode="rgb",
				target_size=size,
			)

			with image:
				images.append(np.array(image, dtype=np.uint8))

			labels.append(label)

	return (
		np.stack(images),
		np.array(labels, dtype=np.int64),
		class_names,
	)
