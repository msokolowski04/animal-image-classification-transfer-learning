# Animal Image Classification: CNNs and Transfer Learning

This project compares convolutional neural networks and transfer learning on a small animal image dataset. It evaluates a custom CNN, an ImageNet-pretrained MobileNetV2 with a frozen feature extractor and trainable classification head, and a partially fine-tuned MobileNetV2. A simple dense model is also included as a baseline.

The goal is to compare classification quality, training time, and model size, then determine which approach is the best fit for this dataset.

## Models

- **Custom CNN** — trained from scratch.
- **MobileNetV2 (frozen backbone)** — uses ImageNet-pretrained features and trains a new classification head.
- **MobileNetV2 (fine-tuned)** — continues training the last 50 backbone layers, while keeping batch-normalization layers frozen.
- **Dense baseline** — a non-convolutional reference model.

## Dataset

Place the dataset in `Zwierzontka/`, with one subfolder per class. This project currently uses four classes—`Borsuk`, `Ratel`, `Skunks`, and `Szop`—with 20 images each.

```text
Zwierzontka/
├── Borsuk/
├── Ratel/
├── Skunks/
└── Szop/
```

Images are loaded as RGB and resized to 300 × 300 pixels. The data is split into stratified training, validation, and test sets (64%, 16%, and 20%, respectively).

## Run

Install the required Python packages:

```bash
pip install tensorflow numpy scikit-learn matplotlib
```

Run the experiment from the project root:

```bash
python main.py
```

Training histories are written to CSV files in the project root. The script prints validation and test metrics, parameter counts, and training times, then displays loss curves and test-set confusion matrices.

## Evaluation

The experiment reports validation loss and accuracy, test accuracy, macro-averaged F1 score, total and trainable parameter counts, and training time. The fine-tuned model's reported time includes both the frozen-backbone training phase and fine-tuning.

The best approach should be selected from the measured results, balancing classification quality against training cost and model size. No fixed winner is stated here because the outcome depends on the actual run and hardware.
