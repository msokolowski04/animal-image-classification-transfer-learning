from data import read_pictures
from draw import draw_results
from training import compile_and_train, save_history
from models import build_dense_baseline, build_cnn, build_mobilenetv2, prepare_finetuning
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score

if __name__ == '__main__':
	gpus = tf.config.list_physical_devices("GPU")

	if gpus:
		print("TensorFlow widzi GPU:", gpus)
	else:
		print("TensorFlow nie wykrył GPU — obliczenia będą na CPU.")


	tf.keras.utils.set_random_seed(42)
	X_all, y_all, class_names = read_pictures(
		catalog="Zwierzontka",
		size=(300, 300)
	)
	print(f"Wszystkie obrazy: {X_all.shape} {y_all.shape} {class_names}")
	print(f"Klasy: {class_names} ({len(class_names)})")
	print(f"Typ danych i zakres pikseli: {X_all.dtype} {X_all.min()}-{X_all.max()}")

	X_data, X_test, y_data, y_test = train_test_split(
		X_all, y_all,
		test_size=0.2,
		stratify=y_all,
		random_state=42
	)

	X_train, X_val, y_train, y_val = train_test_split(
		X_data, y_data,
		test_size=0.2,
		stratify=y_data,
		random_state=42
	)

	print("Trening / walidacja / test:", len(X_train), len(X_val), len(X_test))
	print("Liczba obrazów klas w treningu:", np.bincount(y_train))
	print("Liczba obrazów klas w walidacji:", np.bincount(y_val))
	print("Liczba obrazów klas w teście:", np.bincount(y_test))
	densestr = "Model bazowy (punkt odniesienia)"
	cnnstr = "Samodzielna sieć konwolucyjna"
	mob = "MobileNetV2 — głowica"
	finetuned = "MobileNetV2 — dostrojony"

	dense_model, dense_history, dense_time = compile_and_train(
		build_dense_baseline(
			X_train.shape[1:],
			num_classes=len(class_names)
		),
		densestr,
		X_train, y_train, X_val, y_val,
		lr=0.0004,
		min_lr=0.00015,
		patience_reduce=5,
		patience_early=8
	)
	save_history(dense_history, "dense_history.csv")

	cnn_model, cnn_history, cnn_time = compile_and_train(
		build_cnn(
			X_train.shape[1:],
			num_classes = len(class_names),
		),
		cnnstr,
		X_train, y_train, X_val, y_val,
		lr=0.0002,
		min_lr=0.00005,
		patience_reduce=3,
		patience_early=10,
		verbose=0,
		wdc=0.00008
	)
	save_history(cnn_history, "cnn_history.csv")

	mobilenet_model, mobilenet_history, mobilenet_time = compile_and_train(
		build_mobilenetv2(
			X_train.shape[1:],
			num_classes = len(class_names),
		),
		mob,
		X_train, y_train, X_val, y_val,
		lr=0.00038,
		min_lr=0.000155,
		patience_reduce = 5,
		patience_early = 8
	)
	save_history(mobilenet_history, "mobilenet_history.csv")

	finetuned_model = prepare_finetuning(mobilenet_model, last_layers=50)
	finetuned_model, finetuned_history, finetuned_time = compile_and_train(
		finetuned_model,
		finetuned,
		X_train, y_train, X_val, y_val,
		lr=0.00001,
		min_lr=0.000005,
		patience_reduce=5,
		patience_early=8,
		verbose=2,
	)
	finetuned_total_time = mobilenet_time + finetuned_time
	save_history(finetuned_history, "finetuned_history.csv")

	best_model = min(
		[dense_model, cnn_model, mobilenet_model, finetuned_model],
		key=lambda x: x.evaluate(X_val, y_val, verbose=0)[0],
	)

	test_loss, test_accuracy = best_model.evaluate(X_test, y_test, verbose=0)
	print("Błąd testowy:", test_loss)
	print("Trafność testowa:", test_accuracy)

	results = []
	for name, model, total_time in [
		(densestr, dense_model, dense_time),
		(cnnstr, cnn_model, cnn_time),
		(mob, mobilenet_model, mobilenet_time),
		(finetuned, finetuned_model, finetuned_total_time),
	]:
		val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
		logits = model.predict(X_test, verbose=0)
		y_pred = np.argmax(logits, axis=1)

		test_accuracy = accuracy_score(y_test, y_pred)
		test_f1 = f1_score(
			y_test,
			y_pred,
			labels=np.arange(len(class_names)),
			average="macro",
			zero_division=0,
		)

		trainable_params = sum(
			int(np.prod(weight.shape)) for weight in model.trainable_weights
		)

		results.append({
			"model": name,
			"val_loss": val_loss,
			"val_accuracy": val_accuracy,
			"test_accuracy": test_accuracy,
			"test_f1_macro": test_f1,
			"params": model.count_params(),
			"trainable_params": trainable_params,
			"time": total_time,
		})

	for result in results:
		print(
			f"{result['model']}: "
			f"val_loss={result['val_loss']:.3f}, "
			f"val_acc={result['val_accuracy']:.3f}, "
			f"test_acc={result['test_accuracy']:.3f}, "
			f"F1_macro={result['test_f1_macro']:.3f}, "
			f"parametry={result['params']}, "
			f"uczone={result['trainable_params']}, "
			f"czas={result['time']:.1f} s"
		)

	draw_results(
		[
			("CNN", cnn_model, cnn_history, True),
			("MobileNetV2", mobilenet_model, mobilenet_history, True),
			("MobileNetV2 po dostrojeniu", finetuned_model, finetuned_history, True),
		],
		X_test,
		y_test,
		class_names
	)
