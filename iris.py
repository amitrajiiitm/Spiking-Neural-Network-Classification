#!/usr/bin/env python3
"""
snn_iris_latency_modified_with_plots.py

Full training script with:
 - learning rule (eligibility traces, 3-factor modulation)
 - per-epoch evaluation on train/val/test
 - tracking of accuracies and train loss per epoch
 - plotting: accuracy curves, loss, combined plot, and boxplot of accuracies
"""
import numpy as np
import math
import random
import argparse
import sys
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# optional pandas for UCI/local CSV loading
try:
    import pandas as pd
except Exception:
    pd = None

# reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# -------------------------
# Config / hyperparams
# -------------------------
P_PER_FEATURE = 20   # population units per feature , in case of irish this is fixed.
T_ENC = 20           # encoding window (timesteps)
N_FEATURES = 4
N_IN = N_FEATURES * P_PER_FEATURE
N_HIDDEN = 50
N_OUT = 3

TAU_MEM = 20.0
DT = 1.0
V_TH = 1.0
V_RESET = 0.0

# Eligibility trace time constants (τε from paper)
EPS_INPUT_TAU = 20.0
EPS_H_TAU = 20.0
EPS_OUT_TAU = 20.0
DECAY_IN = math.exp(-DT / max(1e-9, EPS_INPUT_TAU))
DECAY_H = math.exp(-DT / max(1e-9, EPS_H_TAU))
DECAY_OUT = math.exp(-DT / max(1e-9, EPS_OUT_TAU))

ETA = 0.5             # learning rate (used as base LR for Adam step scale)
EPOCHS = 70
BATCH_SHUFFLE = True

# encoding receptive fields
RECEPTIVE_MU = np.linspace(0.0, 1.0, P_PER_FEATURE)
RECEPTIVE_SIGMA = 0.12  # overlap; tuneable

# gating rule during training
GATE_FACTOR = 1.5  # From paper

# weight decay (L2-like factor applied each Adam step)
WEIGHT_DECAY = 1e-4

# refractory steps when spike occurs
REFR_STEPS = 1

# small eps and clamped eligibility value
EPS = 1e-12
ELIGIBILITY_CLAMP = 0.01  # From paper: "clamped to a small minimum value (~0.01)"

# weight clipping
W_CLIP = 5.0

# -------------------------
# Utilities
# -------------------------
def make_target_spiketrain(T, n_out, label, pulse_every=5):
    """Create target spike train that fires every pulse_every timesteps"""
    tgt = np.zeros((T, n_out), dtype=np.float32)
    for t in range(0, T, pulse_every):
        tgt[t, label] = 1.0
    return tgt

# this class will insure at the very begining the membrane potential and refractery period is zero(or at threshold).
class LIFState:
    def __init__(self, n, tau_mem=TAU_MEM, v_th=V_TH):
        self.n = n
        self.v = np.zeros(n, dtype=np.float32)
        self.refr = np.zeros(n, dtype=np.int32)
        self.tau_mem = tau_mem
        self.v_th = v_th
        self.alpha = math.exp(-DT / max(1e-9, tau_mem))

    def reset(self):
        self.v.fill(0.0)
        self.refr.fill(0)

def lif_step(v, I, alpha, v_th, refr, refr_steps=0, v_reset=V_RESET):
    v = alpha * v + I
    if np.any(refr > 0):
        mask = (refr > 0) # this line is making an array where refr > 0.
        v[mask] = v_reset
        # this will ensure the refer will not have -ve values. 
        refr[mask] = np.maximum(refr[mask] - 1, 0)
    spikes = (v >= v_th).astype(np.float32)
    if np.any(spikes): #spikes stores 0's and 1's
        v[spikes == 1] = v_reset #reseting the voltage where spike is 1
        if refr_steps > 0:
            refr[spikes == 1] = refr_steps
    return spikes, v, refr

def update_eligibility_trace(eligibility, spikes, decay_rate, clamp_value=ELIGIBILITY_CLAMP):
    """
    Eq.7: epsilon_i(t) = 1 if S_i(t)=1 else epsilon_i(t-1)*exp(-dt/τε)
    clamp to minimum to avoid silent neurons
    """
    spiked_mask = (spikes == 1)
    new_elig = eligibility * decay_rate
    new_elig[spiked_mask] = 1.0
    new_elig = np.maximum(new_elig, clamp_value) # this will insure the potential will not become too small.
    return new_elig

def population_latency_encode(sample, T=T_ENC, P=P_PER_FEATURE, mu=RECEPTIVE_MU, sigma=RECEPTIVE_SIGMA, threshold=1e-3):
    T = int(T)
    spikes = np.zeros((T, N_FEATURES * P), dtype=np.uint8)
    for f in range(N_FEATURES):
        val = float(sample[f])
        resp = np.exp(-0.5 * ((val - mu) ** 2) / (sigma ** 2))
        idxs = np.where(resp > threshold)[0]   # this will give an array of indiex.
        for idx in idxs:
            r = float(resp[idx])
            latency = int(round((1.0 - r) * (T - 1)))
            latency = max(0, min(T - 1, latency))
            spikes[latency, f * P + idx] = 1
    return spikes

# -------------------------
# Dataset loaders
# -------------------------

#THIS FUNCTION WILL RETURN THE 6 VECTOR DERIVING FROM THE DATASET WHICH WILL BE USINNG FOR THE
# TRAINING AND TESTING AND VALIDATION ---
def load_iris_splits_from_sklearn(test_size=0.15, val_size=0.05):
    from sklearn.datasets import load_iris
    d = load_iris()
    X = d['data']
    y = d['target']
    scaler = MinMaxScaler()
    Xn = scaler.fit_transform(X)
    # this function is cliping the array X and Y which is used for training.
    X_trainval, X_test, y_trainval, y_test = train_test_split(Xn, y, test_size=test_size, random_state=SEED, stratify=y)
    val_rel = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=val_rel, random_state=SEED, stratify=y_trainval)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)

# -------------------------
# Weight initialization (Xavier-like)
# -------------------------
def init_model(n_in=N_IN, n_hidden=N_HIDDEN, n_out=N_OUT):
    # this will make a weight matrix of sape (n_hidden, n_in) and (n_out, n_hidden) and 
    # "np.sqrt(2.0 / (n_in + n_hidden))" this is their because that weight should not be too large.
    W_in = np.random.randn(n_hidden, n_in).astype(np.float32) * np.sqrt(2.0 / (n_in + n_hidden))
    W_out = np.random.randn(n_out, n_hidden).astype(np.float32) * np.sqrt(2.0 / (n_hidden + n_out))
    return W_in, W_out

# -------------------------
# Training (vectorized per-sample accum + Adam)
# -------------------------
def run_epoch(samples_X, samples_y, mode, W_in, W_out, adam_state):
    idxs = list(range(len(samples_y)))
    if BATCH_SHUFFLE and mode == 'train':
        random.shuffle(idxs)
    correct = 0
    total = 0
    epoch_loss = 0.0  # sum of per-sample losses (only for 'train' mode)

    for i in idxs:
        x = samples_X[i]
        label = int(samples_y[i])

        spikes_in = population_latency_encode(x, T=T_ENC, P=P_PER_FEATURE).astype(np.float32)
        T_steps, N_in = spikes_in.shape
        n_hidden = W_in.shape[0] 
        n_out = W_out.shape[0]

        state_h = LIFState(n_hidden, tau_mem=TAU_MEM, v_th=V_TH)
        state_out = LIFState(n_out, tau_mem=TAU_MEM, v_th=V_TH)

        # eligibility traces per neuron (hidden & output)
        eps_h = np.zeros(n_hidden, dtype=np.float32)
        eps_out = np.zeros(n_out, dtype=np.float32)

        # this is array which will store the 
        accum_dW_in = np.zeros_like(W_in, dtype=np.float32)
        accum_dW_out = np.zeros_like(W_out, dtype=np.float32)

        S_out_all = np.zeros((T_steps, n_out), dtype=np.float32)

        if mode == 'train':
            target = make_target_spiketrain(T_steps, n_out, label, pulse_every=5)
        else:
            target = np.zeros((T_steps, n_out), dtype=np.float32) # this ensure that validation and testing spikes is 0.

        # compute per-sample loss (sum of 0.5 * (target-S)^2 over timesteps and outputs)
        sample_loss = 0.0

        for t in range(T_steps):
            s_in_t = spikes_in[t]  # shape (N_in,)

            # hidden layer
            I_h = W_in.dot(s_in_t)
            S_h_t, state_h.v, state_h.refr = lif_step(state_h.v, I_h, state_h.alpha, state_h.v_th, state_h.refr, refr_steps=REFR_STEPS)
            S_h_t = S_h_t.astype(np.float32)

            # update hidden eligibility
            eps_h = update_eligibility_trace(eps_h, S_h_t, DECAY_H)

            # output layer
            I_out = W_out.dot(S_h_t)
            S_out_t, state_out.v, state_out.refr = lif_step(state_out.v, I_out, state_out.alpha, state_out.v_th, state_out.refr, refr_steps=REFR_STEPS)
            S_out_t = S_out_t.astype(np.float32)

            # update output eligibility
            eps_out = update_eligibility_trace(eps_out, S_out_t, DECAY_OUT)

            S_out_all[t, :] = S_out_t

            if mode == 'train':
                # modulatory signal (output)
                M_out = (target[t] - S_out_t)  # shape (n_out,)
                sample_loss += 0.5 * np.sum((target[t] - S_out_t) ** 2)

                # when positive error (should have spiked but didn't), use straight-through on eps_out for propagation
                pos_mask = (M_out > 0)
                eps_out_for_prop = eps_out.copy()
                if np.any(pos_mask):
                    eps_out_for_prop[pos_mask] = 1.0

                # accumulate output weight gradients: outer(M_out, eps_h) scaled by 1/n_hidden
                accum_dW_out += np.outer(M_out, eps_h) / max(1, n_hidden)

                # backpropagate to hidden modulatory signal
                M_hidden = W_out.T.dot(M_out)  # shape (n_hidden,)

                # accumulate input weight gradients: outer(M_hidden, s_in_t) scaled by 1/N_in
                accum_dW_in += np.outer(M_hidden, s_in_t) / max(1, N_in)

        # prediction by spike counts
        counts = S_out_all.sum(axis=0)
        pred = int(np.argmax(counts))
        total += 1

        if mode == 'train':
            # gating rule: skip update if correct neuron strongly dominates
            max_others = np.max(np.delete(counts, label)) if n_out > 1 else 0.0
            if counts[label] >= GATE_FACTOR * (max_others + EPS):
                correct += int(pred == label)
                # still add sample_loss to epoch_loss
                epoch_loss += sample_loss
                continue  # skip weight update for this sample

            # normalize per-pattern gradient magnitudes (optional stabilizer)
            norm_in = np.linalg.norm(accum_dW_in)
            norm_out = np.linalg.norm(accum_dW_out)
            if norm_in > 0:
                accum_dW_in = accum_dW_in / norm_in
            if norm_out > 0:
                accum_dW_out = accum_dW_out / norm_out

            # Adam-like update (per-sample)
            adam_state['t'] += 1
            b1, b2 = 0.9, 0.999
            eps_adam = 1e-8
            lr = ETA
            wd = WEIGHT_DECAY

            # update m/v for input
            adam_state['m_in'] = b1 * adam_state['m_in'] + (1 - b1) * accum_dW_in
            adam_state['v_in'] = b2 * adam_state['v_in'] + (1 - b2) * (accum_dW_in ** 2)
            mhat_in = adam_state['m_in'] / (1 - b1 ** adam_state['t'])
            vhat_in = adam_state['v_in'] / (1 - b2 ** adam_state['t'])
            W_in += lr * mhat_in / (np.sqrt(vhat_in) + eps_adam)
            # weight decay:
            W_in -= wd * W_in

            # update m/v for output
            adam_state['m_out'] = b1 * adam_state['m_out'] + (1 - b1) * accum_dW_out
            adam_state['v_out'] = b2 * adam_state['v_out'] + (1 - b2) * (accum_dW_out ** 2)
            mhat_out = adam_state['m_out'] / (1 - b1 ** adam_state['t'])
            vhat_out = adam_state['v_out'] / (1 - b2 ** adam_state['t'])
            W_out += lr * mhat_out / (np.sqrt(vhat_out) + eps_adam)
            W_out -= wd * W_out

            # clip weights for numerical stability
            np.clip(W_in, -W_CLIP, W_CLIP, out=W_in)
            np.clip(W_out, -W_CLIP, W_CLIP, out=W_out)

            correct += int(pred == label)
            epoch_loss += sample_loss
        else:
            # evaluation mode
            correct += int(pred == label)

    acc = correct / max(1, total)
    mean_loss = epoch_loss / max(1, total) if mode == 'train' else 0.0
    return W_in, W_out, acc, mean_loss

# -------------------------
# Runner
# -------------------------
def train_and_evaluate(epochs=EPOCHS):
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_iris_splits_from_sklearn()
    print("Data splits: train=", len(y_train), "val=", len(y_val), "test=", len(y_test))

    # this will initialise the weight.
    W_in, W_out = init_model()
    print("Model initialized: W_in", W_in.shape, "W_out", W_out.shape)

    # initialize adam state AFTER W shapes are known
    adam_state = {
        "m_in": np.zeros_like(W_in, dtype=np.float32),
        "v_in": np.zeros_like(W_in, dtype=np.float32),
        "m_out": np.zeros_like(W_out, dtype=np.float32),
        "v_out": np.zeros_like(W_out, dtype=np.float32),
        "t": 0
    }

    best_val = -1.0
    best_weights = (W_in.copy(), W_out.copy())

    # THESE ARRAY WILL ST
    train_acc_list = []
    val_acc_list = []
    test_acc_list = []
    train_loss_list = []

    for epoch in range(1, epochs + 1):
        # training epoch (returns updated adam_state via mutated dict)
        W_in, W_out, train_acc, train_loss = run_epoch(X_train, y_train, 'train', W_in, W_out, adam_state)
        # small global weight decay per epoch (optional)
        W_in *= (1.0 - WEIGHT_DECAY)
        W_out *= (1.0 - WEIGHT_DECAY)

        # validation & test using current weights (no adam state change)
        _, _, val_acc, _ = run_epoch(X_val, y_val, 'val', W_in, W_out, adam_state)
        _, _, test_acc, _ = run_epoch(X_test, y_test, 'test', W_in, W_out, adam_state)
        

        # making the list and appending the values. 
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)
        test_acc_list.append(test_acc)
        train_loss_list.append(train_loss)

        print(f"Epoch {epoch:03d}: train_acc={train_acc:.3f}  val_acc={val_acc:.3f}  test_acc={test_acc:.3f}  train_loss={train_loss:.4f}")

        if val_acc > best_val + 1e-12:
            best_val = val_acc
            best_weights = (W_in.copy(), W_out.copy())

    # restore best validation weights
    W_in, W_out = best_weights
    # final evaluate on test set with best weights
    _, _, test_acc_final, _ = run_epoch(X_test, y_test, 'test', W_in, W_out, adam_state)
    print("Training finished. Best val_acc=", best_val)
    print("Final test accuracy (best model):", test_acc_final)

    history = {
        "train_acc": train_acc_list,
        "val_acc": val_acc_list,
        "test_acc": test_acc_list,
        "train_loss": train_loss_list
    }
    return W_in, W_out, history

# -------------------------
# Plotting utilities
# -------------------------
def plot_results(train_acc_list, val_acc_list, test_acc_list, train_loss_list):
    epochs = np.arange(1, len(train_acc_list) + 1)

    # Accuracy curves
    plt.figure(figsize=(12,5))
    plt.plot(epochs, train_acc_list, 'o-', label="Train Accuracy")
    plt.plot(epochs, val_acc_list, 's-', label="Validation Accuracy")
    plt.plot(epochs, test_acc_list, '^-', label="Test Accuracy")
    plt.xlabel("Epochs")
    plt.ylabel("Accuracy")
    plt.title("Training, Validation & Test Accuracy vs Epochs")
    plt.grid(True)
    plt.legend()
    plt.show()

    # Training Loss
    plt.figure(figsize=(12,5))
    plt.plot(epochs, train_loss_list, 'o-', color='red')
    plt.xlabel("Epochs")
    plt.ylabel("Training Loss")
    plt.title("Training Loss vs Epochs")
    plt.grid(True)
    plt.show()

    # Boxplot of accuracies across epochs
    plt.figure(figsize=(8,6))
    data_to_plot = [train_acc_list, val_acc_list, test_acc_list]
    plt.boxplot(data_to_plot, labels=["Train", "Validation", "Test"], showmeans=True)
    plt.ylabel("Accuracy")
    plt.title("Boxplot of Train / Validation / Test Accuracy Across Epochs")
    plt.grid(True)
    plt.show()

    # Combined Accuracy + Loss (dual axis)
    fig, ax1 = plt.subplots(figsize=(12,5))
    color_acc = 'tab:blue'
    color_loss = 'tab:red'

    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Accuracy', color=color_acc)
    ax1.plot(epochs, train_acc_list, 'o-', label="Train Acc", color=color_acc)
    ax1.plot(epochs, val_acc_list, 's-', label="Val Acc", color='tab:green')
    ax1.plot(epochs, test_acc_list, '^-', label="Test Acc", color='tab:orange')
    ax1.tick_params(axis='y', labelcolor=color_acc)
    ax1.grid(True)

    ax2 = ax1.twinx()
    ax2.set_ylabel('Training Loss', color=color_loss)
    ax2.plot(epochs, train_loss_list, 'o--', label="Train Loss", color=color_loss)
    ax2.tick_params(axis='y', labelcolor=color_loss)

    fig.tight_layout()
    fig.suptitle("Training/Validation/Test Accuracy & Training Loss vs Epochs", y=1.02)
    fig.legend(loc='upper center', ncol=4)
    plt.show()

# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    args = parser.parse_args()

    W_in, W_out, history = train_and_evaluate(epochs=args.epochs)
    np.save("W_in_modified.npy", W_in)
    np.save("W_out_modified.npy", W_out)
    print("Saved trained weights to W_in_modified.npy and W_out_modified.npy")

    # call plotting with collected lists
    plot_results(history["train_acc"], history["val_acc"], history["test_acc"], history["train_loss"])

if __name__ == "__main__":
    main()
