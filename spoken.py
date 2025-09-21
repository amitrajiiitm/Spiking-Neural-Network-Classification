#!/usr/bin/env python3
"""
recobad.py
SNN classifier for Free Spoken Digits Dataset (FSDD)
with population threshold encoding and eligibility-trace learning.
"""

import os
import argparse
import numpy as np
import librosa
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from scipy.interpolate import make_interp_spline

# ---------------------
# Hyperparameters
# ---------------------
N_FEATURES = 23
T = 30
NUM_THRESHOLDS = 15
EXTRA_GLOBAL_FEATURES = 3

INPUT_NEURONS = N_FEATURES * NUM_THRESHOLDS * 2 + EXTRA_GLOBAL_FEATURES
HIDDEN_NEURONS = 300
OUTPUT_NEURONS = 10
EPOCHS = 50
SEED = 42

LEARNING_RATE = 0.01
EPSILON = 0.01
TAU_EPSILON = 5.0
DT = 1.0

np.random.seed(SEED)

# ---------------------
# Dataset loader
# ---------------------
def load_fsdd_dataset(folder_path, n_features=N_FEATURES, t_steps=T, num_thresholds=NUM_THRESHOLDS):
    X, y = [], []
    for fname in os.listdir(folder_path):
        if fname.endswith('.wav'):
            try:
                label = int(fname.split('_')[0])
                fpath = os.path.join(folder_path, fname)
                audio, sr = librosa.load(fpath, sr=8000, mono=True)
                if len(audio) == 0:
                    continue

                mel_spec = librosa.feature.melspectrogram(y=audio, sr=sr, n_mels=n_features, n_fft=512, hop_length=128)
                log_mel = librosa.power_to_db(mel_spec)
                log_mel = (log_mel - log_mel.min()) / (log_mel.max() - log_mel.min() + 1e-9)

                n_mels, t = log_mel.shape
                if t < t_steps:
                    log_mel = np.pad(log_mel, ((0, 0), (0, t_steps - t)), mode='constant')
                else:
                    log_mel = log_mel[:, :t_steps]

                thresholds = np.linspace(0.0, 1.0, num_thresholds)
                input_vector = []
                for band in range(n_mels):
                    for thr in thresholds:
                        onset = np.sum(log_mel[band] >= thr) / t_steps
                        offset = np.sum(log_mel[band] <= thr) / t_steps
                        input_vector.extend([onset, offset])

                input_vector.extend([
                    np.mean(log_mel),
                    np.max(log_mel),
                    np.min(log_mel)
                ])

                X.append(np.array(input_vector))
                y.append(label)

            except Exception as e:
                print(f"Error processing {fname}: {e}")
                continue

    X = np.array(X)
    y = np.array(y)
    print(f"Loaded {len(X)} samples from {folder_path}, input neurons per sample = {X.shape[1]}")
    return X, y

# ---------------------
# Simple SNN model
# ---------------------
class SimpleSNN:
    def __init__(self, input_size, hidden_size, output_size, lr=LEARNING_RATE, epsilon=EPSILON, tau_epsilon=TAU_EPSILON, dt=DT):
        self.W_in = np.random.randn(hidden_size, input_size) * 0.1
        self.W_out = np.random.randn(output_size, hidden_size) * 0.1
        self.eps_in = np.zeros(input_size)
        self.eps_hidden = np.zeros(hidden_size)
        self.lr = lr
        self.epsilon = epsilon
        self.tau_epsilon = tau_epsilon
        self.dt = dt

    def forward(self, x):
        self.u_hidden = np.dot(self.W_in, x)
        self.s_hidden = 1 / (1 + np.exp(-self.u_hidden))
        self.u_out = np.dot(self.W_out, self.s_hidden)
        self.s_out = 1 / (1 + np.exp(-self.u_out))
        return self.s_hidden, self.s_out

    def update_weights(self, x, s_hidden, s_out, target):
        dE_du_out = -(target - s_out)
        for i in range(len(self.eps_hidden)):
            if s_hidden[i] > 0:
                self.eps_hidden[i] = 1.0
            else:
                self.eps_hidden[i] *= np.exp(-self.dt / self.tau_epsilon)

        dS_du_hidden = np.maximum(self.epsilon, self.eps_hidden)
        dE_du_hidden = np.dot(self.W_out.T, dE_du_out) * dS_du_hidden

        for k in range(len(target)):
            self.W_out[k] += -self.lr * dE_du_out[k] * s_hidden

        for j in range(len(s_hidden)):
            self.W_in[j] += -self.lr * dE_du_hidden[j] * x

    def get_total_trainable_params(self):
        return self.W_in.size + self.W_out.size

# ---------------------
# Plotting function
# ---------------------


def plot_results(train_acc_list, val_acc_list, test_acc_list, train_loss_list):
    epochs = np.arange(1, len(train_acc_list) + 1)

    # Smooth curves using spline interpolation
    epochs_smooth = np.linspace(1, len(train_acc_list), 300)

    train_acc_smooth = make_interp_spline(epochs, train_acc_list)(epochs_smooth)
    val_acc_smooth = make_interp_spline(epochs, val_acc_list)(epochs_smooth)
    test_acc_smooth = make_interp_spline(epochs, test_acc_list)(epochs_smooth)
    train_loss_smooth = make_interp_spline(epochs, train_loss_list)(epochs_smooth)

    # Accuracy curves
    plt.figure(figsize=(12,5))
    plt.plot(epochs_smooth, train_acc_smooth, label="Train Accuracy", linewidth=2)
    plt.plot(epochs_smooth, val_acc_smooth, label="Validation Accuracy", linewidth=2)
    plt.plot(epochs_smooth, test_acc_smooth, label="Test Accuracy", linewidth=2)
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Training, Validation & Test Accuracy vs Epochs (Smoothed)")
    plt.grid(True)
    plt.legend()
    plt.show()

    # Training Loss
    plt.figure(figsize=(12,5))
    plt.plot(epochs_smooth, train_loss_smooth, label="Train Loss", linewidth=2, color='red')
    plt.xlabel("Epochs")
    plt.ylabel("Training Loss")
    plt.title("Training Loss vs Epochs (Smoothed)")
    plt.grid(True)
    plt.show()

    # Boxplot of accuracies (with y-axis from 0.8 to 1.0)
    plt.figure(figsize=(8,6))
    data_to_plot = [train_acc_list, val_acc_list, test_acc_list]
    plt.boxplot(data_to_plot, labels=["Train", "Validation", "Test"], showmeans=True)
    plt.ylim(0.8, 1.0)
    plt.ylabel("Accuracy")
    plt.title("Boxplot of Train / Validation / Test Accuracy Across Epochs (Range 0.8 - 1.0)")
    plt.grid(True)
    plt.show()

    # Combined Accuracy + Loss (dual axis) – smoothed
    fig, ax1 = plt.subplots(figsize=(12,5))
    color_acc = 'tab:blue'
    color_loss = 'tab:red'

    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Accuracy', color=color_acc)
    ax1.plot(epochs_smooth, train_acc_smooth, label="Train Acc", color=color_acc, linewidth=2)
    ax1.plot(epochs_smooth, val_acc_smooth, label="Val Acc", color='tab:green', linewidth=2)
    ax1.plot(epochs_smooth, test_acc_smooth, label="Test Acc", color='tab:orange', linewidth=2)
    ax1.tick_params(axis='y', labelcolor=color_acc)
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Training Loss', color=color_loss)
    ax2.plot(epochs_smooth, train_loss_smooth, label="Train Loss", linestyle='--', color=color_loss, linewidth=2)
    ax2.tick_params(axis='y', labelcolor=color_loss)

    fig.tight_layout()
    fig.suptitle("Smoothed Training/Validation/Test Accuracy & Training Loss vs Epochs", y=1.02)
    fig.legend(loc='upper center', ncol=4)
    plt.show()


# ---------------------
# Training
# ---------------------
def train_and_evaluate(folder_path, epochs=EPOCHS):
    X, y = load_fsdd_dataset(folder_path)

    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.75, random_state=SEED, stratify=y_temp)

    model = SimpleSNN(input_size=X_train.shape[1], hidden_size=HIDDEN_NEURONS, output_size=OUTPUT_NEURONS)
    print(f"Total trainable parameters: {model.get_total_trainable_params()}")

    history = {"train_acc": [], "val_acc": [], "test_acc": [], "train_loss": []}
    best_val_acc = 0.0
    best_test_acc = 0.0

    for ep in range(epochs):
        idx = np.random.permutation(len(X_train))
        X_train, y_train = X_train[idx], y_train[idx]

        train_correct = 0
        train_loss = 0

        for i in range(len(X_train)):
            x = X_train[i]
            target = np.zeros(OUTPUT_NEURONS)
            target[y_train[i]] = 1

            s_hidden, s_out = model.forward(x)
            pred = np.argmax(s_out)
            if pred == y_train[i]:
                train_correct += 1

            train_loss += np.sum((target - s_out) ** 2)
            model.update_weights(x, s_hidden, s_out, target)

        train_acc = train_correct / len(X_train)
        train_loss /= len(X_train)

        val_correct = 0
        for i in range(len(X_val)):
            _, s_out = model.forward(X_val[i])
            if np.argmax(s_out) == y_val[i]:
                val_correct += 1
        val_acc = val_correct / len(X_val)

        test_correct = 0
        for i in range(len(X_test)):
            _, s_out = model.forward(X_test[i])
            if np.argmax(s_out) == y_test[i]:
                test_correct += 1
        test_acc = test_correct / len(X_test)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc = test_acc

        print(f"Epoch {ep+1}: train_acc={train_acc:.3f}, val_acc={val_acc:.3f}, test_acc={test_acc:.3f}, train_loss={train_loss:.4f}")

        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["test_acc"].append(test_acc)
        history["train_loss"].append(train_loss)

    print(f"\nBest validation accuracy: {best_val_acc:.3f}")
    print(f"Corresponding test accuracy: {best_test_acc:.3f}")

    return model.W_in, model.W_out, history

# ---------------------
# Main
# ---------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fsdd_folder", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    W_in, W_out, history = train_and_evaluate(args.fsdd_folder, epochs=args.epochs)

    np.save("W_in_modified.npy", W_in)
    np.save("W_out_modified.npy", W_out)
    print("Saved trained weights to W_in_modified.npy and W_out_modified.npy")

    plot_results(history["train_acc"], history["val_acc"], history["test_acc"], history["train_loss"])

if __name__ == "__main__":
    main()
