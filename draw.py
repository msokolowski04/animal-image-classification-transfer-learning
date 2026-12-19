import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

def draw_results(models, X_test, y_test, class_names):
	fig, axes = plt.subplots(
		1, len(models), figsize=(6 * len(models), 5), layout="constrained"
	)

	for ax, (name, model, history, want_print) in zip(np.atleast_1d(axes), models):
		if not want_print:
			continue

		metrics = history.history
		epochs = range(1, len(metrics["loss"]) + 1)

		ax.plot(epochs, metrics["loss"], label="Trening")
		ax.plot(epochs, metrics["val_loss"], label="Walidacja")
		ax.set(title=name, xlabel="Epoka", ylabel="Loss")
		ax.legend()
		ax.grid(True)

		logits = model.predict(X_test, batch_size=256, verbose=0)
		y_pred = np.argmax(logits, axis=1)
		cm = confusion_matrix(
			y_test, y_pred, labels=np.arange(len(class_names))
		)

		fig_cm, ax_cm = plt.subplots(figsize=(10, 9), layout="constrained")
		display = ConfusionMatrixDisplay(cm, display_labels=class_names)
		display.plot(
			ax=ax_cm, cmap="Blues", colorbar=False,
			xticks_rotation=45, values_format="d",
		)
		ax_cm.set(
			xlabel="Klasa przewidziana",
			ylabel="Klasa prawdziwa",
			title=f"Macierz pomyłek {name} — zbiór testowy",
		)

	plt.show()