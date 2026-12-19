import time
import csv
from keras.src.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import losses
from tensorflow.keras.optimizers import AdamW

def save_history(history, filename):
	metrics = history.history

	with open(filename, "w", newline="", encoding="utf-8") as file:
		writer = csv.writer(file)
		writer.writerow(["epoch", *metrics.keys()])
		for epoch, values in enumerate(zip(*metrics.values()), start=1):
			writer.writerow([epoch, *values])


def compile_and_train(model, name, X_train, y_train, X_val, y_val, lr, min_lr, patience_reduce, patience_early, verbose=0, wdc=0.0001):
	model.compile(
		optimizer=AdamW(learning_rate=lr, weight_decay=wdc),
		loss=losses.SparseCategoricalCrossentropy(from_logits=True),
		metrics=["accuracy"]
	)

	reduce_lr = ReduceLROnPlateau(
		monitor="val_loss", mode="min", factor=0.5, patience=patience_reduce,
		min_delta=0.0, min_lr=min_lr
	)

	early_stopping_vl = EarlyStopping(
		monitor="val_loss",
		patience=patience_early,
		restore_best_weights=True,
	)

	early_stopping_va = EarlyStopping(
		monitor="val_accuracy",
		patience=patience_early,
		restore_best_weights=True,
	)

	start = time.perf_counter()
	history = model.fit(
		X_train,
		y_train,
		validation_data=(X_val, y_val),
		epochs=50,
		batch_size=8,
		verbose=verbose,
		callbacks=[early_stopping_vl, early_stopping_va, reduce_lr]
	)
	elapsed = time.perf_counter() - start

	val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
	print(name)
	print("Parametry:", model.count_params())
	print("Błąd walidacyjny:", val_loss)
	print("Trafność walidacyjna:", val_accuracy)
	print("Czas uczenia:", round(elapsed, 4))
	print("----------------------------------------")

	return model, history, elapsed