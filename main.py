"""
k-Nearest Neighbors & Nearest Centroid on Fashion-MNIST
-----------------------------------------------------
Implements multiple distance metrics (Euclidean, Manhattan, Cosine)
and evaluates performance across:
- different k values
- different dataset sizes

Author: Grigoris Liatsos
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import csv
import time
import os
from tensorflow.keras.datasets import fashion_mnist
from collections import Counter
import random
random.seed(42)


# =========================================================
# ΠΑΡΑΜΕΤΡΟΙ ΠΕΙΡΑΜΑΤΟΣ
# =========================================================
TRAIN_SIZE = 60000  # Αριθμός δειγμάτων εκπαίδευσης
TEST_SIZE = 10000    # Αριθμός δειγμάτων ελέγχου

# Δημιουργία φακέλου για την αποθήκευση των αποτελεσμάτων βάσει των μεγεθών
results_dir = f"train{TRAIN_SIZE}_test{TEST_SIZE}"
os.makedirs(results_dir, exist_ok=True)

# Ονόματα κατηγοριών του Fashion MNIST
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']
folders = [
    "train5000_test500",
    "train10000_test1000",
    "train20000_test5000",
    "train30000_test5000",
    "train40000_test10000",
    "train50000_test10000"
]

# Βασικές ρυθμίσεις για τα γραφήματα
plt.style.use('default')
plt.rcParams['axes.facecolor'] = 'white'
# =========================================================
# ΦΟΡΤΩΣΗ ΔΕΔΟΜΕΝΩΝ
# =========================================================
def load_dataset(train_limit, test_limit):
    # Φόρτωση του dataset από την Keras
    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = fashion_mnist.load_data()

    # Μετατροπή των εικόνων (28x28) σε μονοδιάστατα διανύσματα (784,) και κανονικοποίηση στο [0, 1]
    x_train = x_train_raw.reshape(x_train_raw.shape[0], -1).astype(np.float32) / 255.0
    x_test = x_test_raw.reshape(x_test_raw.shape[0], -1).astype(np.float32) / 255.0

    return x_train[:train_limit], y_train_raw[:train_limit], x_test[:test_limit], y_test_raw[:test_limit]

X_train, y_train, X_test, y_test = load_dataset(TRAIN_SIZE, TEST_SIZE)
print(f"Dataset loaded: {TRAIN_SIZE} train / {TEST_SIZE} test")


# =========================================================
# ΥΠΟΛΟΓΙΣΜΟΣ ΑΠΟΣΤΑΣΕΩΝ
# =========================================================
def compute_distances(X_train, X_test, metric="euclidean"):
    """
    Υπολογίζει τον πίνακα αποστάσεων μεταξύ συνόλου εκπαίδευσης και ελέγχου.

    Υποστηριζόμενες μετρικές:
    - euclidean (L2)
    - manhattan (L1)
    - cosine
    """

    if metric == "euclidean":
        # Ευκλείδεια απόσταση (L2)
        # Χρήση της ταυτότητας: ||x - y||^2 = ||x||^2 + ||y||^2 - 2x·y
        dists = np.sqrt(
            np.maximum(0,
                np.sum(X_test ** 2, axis=1)[:, np.newaxis] +
                np.sum(X_train ** 2, axis=1) -
                2 * np.dot(X_test, X_train.T)
            )
        )

    elif metric == "manhattan":
        # Απόσταση Manhattan (L1)
        # Υλοποίηση με loop
        num_test = X_test.shape[0]
        num_train = X_train.shape[0]

        dists = np.zeros((num_test, num_train))

        for i in range(num_test):
            dists[i, :] = np.sum(
                np.abs(X_train - X_test[i, :]),
                axis=1
            )

    elif metric == "cosine":
        # Απόσταση συνημιτόνου (Cosine Distance)
        # Cosine distance = 1 - cosine similarity
        dot = np.dot(X_test, X_train.T)

        norm_test = np.linalg.norm(X_test, axis=1)[:, np.newaxis]
        norm_train = np.linalg.norm(X_train, axis=1)

        # Προσθήκη μικρής σταθεράς για αποφυγή division by zero
        dists = 1 - (dot / (norm_test * norm_train + 1e-8))

    else:
        raise ValueError(f"Unknown metric: {metric}")

    return dists
#==========================================================
# ΥΛΟΠΟΙΗΣΗ kNN (k-Nearest Neighbors)
# =========================================================
class KNN:
    """
    k-Nearest Neighbors classifier.
    Lazy learning algorithm: stores training data and computes distances at prediction time.
    """
    def __init__(self, k=3, metric="euclidean"):
        self.k = k
        self.metric_name = metric

    def fit(self, X, y):
        # Ο kNN απλώς αποθηκεύει τα δεδομένα (Lazy Learner)
        self.X_train = X
        self.y_train = y

    def predict(self, X_test):
        # Υπολογισμός όλων των αποστάσεων
        dists = compute_distances(self.X_train, X_test, self.metric_name)
        preds = []

        for i in range(len(X_test)):
            # Εύρεση των k πλησιέστερων γειτόνων
            nearest = np.argsort(dists[i])[:self.k]
            labels = self.y_train[nearest]
            # Πλειοψηφική ψηφοφορία (Majority Vote)
            vote = Counter(labels).most_common(1)[0][0]
            preds.append(vote)

        return np.array(preds)

# =========================================================
# ΥΛΟΠΟΙΗΣΗ NEAREST CENTROID
# =========================================================
class NearestCentroid:
    """
    Nearest Centroid classifier.
    Represents each class by its mean vector (centroid).
    """
    def __init__(self, metric="euclidean"):
        self.metric_name = metric

    def fit(self, X, y):
        # Υπολογισμός του μέσου όρου (κεντροειδές) για κάθε κλάση
        self.classes = np.unique(y)
        self.centroids = np.array([X[y == c].mean(axis=0) for c in self.classes])

    def predict(self, X_test):
        # Ταξινόμηση βάσει της απόστασης από το πλησιέστερο κεντροειδές
        dists = compute_distances(self.centroids, X_test, self.metric_name)
        return np.argmin(dists, axis=1)

# =========================================================
# ΜΕΤΡΙΚΕΣ ΑΞΙΟΛΟΓΗΣΗΣ
# =========================================================
def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

def confusion_matrix_manual(y_true, y_pred, n_classes=10):
    """Δημιουργία πίνακα σύγχυσης (Confusion Matrix)."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t][p] += 1
    return cm

# =========================================================
# ΟΠΤΙΚΟΠΟΙΗΣΗ
# =========================================================
def plot_confusion(y_true, y_pred, title, filename, target_dir):
    """Σχεδίαση και αποθήκευση Heatmap για τον πίνακα σύγχυσης."""
    cm = confusion_matrix_manual(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(f"{target_dir}/{filename}.png")
    plt.close()

def plot_predictions(X_test, y_test, y_pred, num_correct=5, num_wrong=5):
    """Εμφάνιση δειγμάτων που ταξινομήθηκαν σωστά και λάθος."""
    correct_idx = np.where(y_pred == y_test)[0]
    wrong_idx = np.where(y_pred != y_test)[0]

    correct_samples = np.random.choice(correct_idx, num_correct, replace=False)
    wrong_samples = np.random.choice(wrong_idx, num_wrong, replace=False)

    fig, axes = plt.subplots(2, max(num_correct, num_wrong), figsize=(15, 5))

    # Πρώτη σειρά: Σωστά
    for i, idx in enumerate(correct_samples):
        img = X_test[idx].reshape(28, 28)
        axes[0, i].imshow(img, cmap='gray')
        axes[0, i].set_title(f"Correct\nTrue: {y_test[idx]} Pred: {y_pred[idx]}")
        axes[0, i].axis('off')

    # Δεύτερη σειρά: Λάθη
    for i, idx in enumerate(wrong_samples):
        img = X_test[idx].reshape(28, 28)
        axes[1, i].imshow(img, cmap='gray')
        axes[1, i].set_title(f"Wrong\nTrue: {y_test[idx]} Pred: {y_pred[idx]}")
        axes[1, i].axis('off')

    plt.tight_layout()
    plt.show()

# =========================================================
# PER CLASS ACCURACY
# =========================================================
def per_class_accuracy(y_true, y_pred, num_classes=10):
    acc_per_class = {}

    for c in range(num_classes):
        idx = (y_true == c)
        if np.sum(idx) == 0:
            acc = 0
        else:
            acc = np.mean(y_pred[idx] == y_true[idx])
        acc_per_class[c] = acc

    return acc_per_class


def print_per_class_accuracy(acc_dict):
    print("\nPer-class accuracy:")
    for c, acc in acc_dict.items():
        print(f"Class {c}: {acc:.4f}")

# =========================================================
# BAR PLOT
# =========================================================
def plot_per_class_accuracy(acc_dict):
    classes = list(acc_dict.keys())
    accs = list(acc_dict.values())

    plt.figure()
    plt.bar(classes, accs)
    plt.xlabel("Class")
    plt.ylabel("Accuracy")
    plt.title("Per-Class Accuracy")
    plt.show()

# =========================================================
# ΕΚΤΕΛΕΣΗ ΠΕΙΡΑΜΑΤΩΝ
# =========================================================
results = []
metrics_to_test = ["euclidean", "manhattan", "cosine"]

# --- Δοκιμή kNN για διάφορα k και μετρικές ---
for k in [1, 3, 5]:
    for metric in metrics_to_test:

        print(f"\nRunning kNN: k={k}, metric={metric}")

        model = KNN(k=k, metric=metric)
        model.fit(X_train, y_train)

        start = time.time()
        preds = model.predict(X_test)
        duration = time.time() - start

        acc = accuracy(y_test, preds)

        results.append(["kNN", k, metric, acc, round(duration, 2)])
        if k == 3 and metric == "euclidean":
            print("\nShowing sample predictions (Correct vs Wrong)...")
            plot_predictions(X_test, y_test, preds)

        if k == 5 and metric == "cosine":
            print("\nPer-class accuracy (BEST kNN model):")
            acc_dict = per_class_accuracy(y_test, preds)
            print_per_class_accuracy(acc_dict)
            plot_per_class_accuracy(acc_dict)

        plot_confusion(
            y_test, preds,
            f"kNN (k={k}, {metric})",
            f"knn_k{k}_{metric}",
            results_dir
        )

        print(f"Accuracy: {acc:.4f} | Time: {duration:.2f}s")



plt.figure(figsize=(8,6))

for metric in metrics_to_test:
    ks = []
    accs = []

    for r in results:
        model, k, m, acc, _ = r

        if model == "kNN" and m == metric:
            ks.append(int(k))
            accs.append(acc)

    if ks:
        ks, accs = zip(*sorted(zip(ks, accs)))

    plt.plot(ks, accs, marker='o', label=metric)

plt.title(f"Accuracy vs k (train{TRAIN_SIZE}_test{TEST_SIZE})")
plt.xlabel("k")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

save_path = os.path.join(results_dir, "accuracy_vs_k.png")
plt.savefig(save_path, dpi=300)

plt.show()

# --- Δοκιμή Nearest Centroid ---
for metric in metrics_to_test:

    print(f"\nRunning Nearest Centroid: metric={metric}")

    model = NearestCentroid(metric=metric)
    model.fit(X_train, y_train)

    start = time.time()
    preds = model.predict(X_test)
    duration = time.time() - start

    acc = accuracy(y_test, preds)

    results.append(["NearestCentroid", "-", metric, acc, round(duration, 2)])

    plot_confusion(y_test, preds,
                   f"Nearest Centroid ({metric})",
                   f"nc_{metric}",
                   results_dir)

    print(f"Accuracy: {acc:.4f} | Time: {duration:.2f}s")

# =========================================================
# SAVE RESULTS
# =========================================================

# Δημιουργία διαδρομής για το CSV αρχείο
csv_path = os.path.join(results_dir, "accuracies.csv")

# Άνοιγμα αρχείου για εγγραφή αποτελεσμάτων
with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)

    # Γράφουμε header (ονόματα στηλών)
    writer.writerow(["Model", "k", "Metric", "Accuracy", "Time_seconds"])

    # Γράφουμε όλα τα αποτελέσματα
    writer.writerows(results)

print("\nResults saved to:", csv_path)


# =========================================================
# ΔΙΑΒΑΣΜΑ ΠΟΛΛΑΠΛΩΝ ΠΕΙΡΑΜΑΤΩΝ (ΑΠΟ ΔΙΑΦΟΡΑ DATASET SIZES)
# =========================================================

# Επεξεργασία κάθε φακέλου ξεχωριστά
for folder in folders:

    csv_path = os.path.join(folder, "accuracies.csv")

    # Αν δεν υπάρχει το αρχείο, το παραλείπουμε
    if not os.path.exists(csv_path):
        print(f"Missing: {csv_path}")
        continue

    # -------------------------
    # ΔΙΑΒΑΣΜΑ CSV
    # -------------------------
    data = []

    # Διαβάζουμε το αρχείο (παραλείπουμε την πρώτη γραμμή - header)
    with open(csv_path, "r") as f:
        lines = f.readlines()[1:]

        for line in lines:
            parts = line.strip().split(",")

            model = parts[0]
            k = parts[1]
            metric = parts[2]
            acc = float(parts[3])

            # Κρατάμε μόνο αποτελέσματα kNN (όχι NearestCentroid)
            if model == "kNN":
                data.append((int(k), metric, acc))

    # -------------------------
    # ΟΜΑΔΟΠΟΙΗΣΗ ΑΝΑ ΜΕΤΡΙΚΗ
    # -------------------------

    # Παίρνουμε μοναδικές μετρικές (euclidean, manhattan, cosine)
    metrics = set([d[1] for d in data])

    # Δημιουργία γραφήματος
    plt.figure(figsize=(8, 6), facecolor='white')

    # Για κάθε μετρική, σχεδιάζουμε καμπύλη Accuracy vs k
    for metric in metrics:

        ks = []
        accs = []

        for k, m, acc in data:
            if m == metric:
                ks.append(k)
                accs.append(acc)

        # Ταξινόμηση ως προς k για σωστό plot

        if ks:
            ks, accs = zip(*sorted(zip(ks, accs)))

        plt.plot(ks, accs, marker='o', label=metric)

    # -------------------------
    # ΡΥΘΜΙΣΕΙΣ ΓΡΑΦΗΜΑΤΟΣ
    # -------------------------
    plt.title(f"Accuracy vs k ({folder})")
    plt.xlabel("k")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    # Αποθήκευση εικόνας στο αντίστοιχο folder
    save_path = os.path.join(folder, "accuracy_vs_k.png")
    plt.savefig(save_path)
    plt.close()

    print(f"Saved: {save_path}")


# =========================================================
# ACCURACY vs TRAINING SIZE (Scaling Analysis)
# =========================================================

train_sizes = []
accuracies = []

# Για κάθε dataset size
for folder in folders:

    csv_path = os.path.join(folder, "accuracies.csv")

    if not os.path.exists(csv_path):
        print(f"Missing: {csv_path}")
        continue

    # -------------------------
    # EXTRACT TRAIN SIZE
    # -------------------------
    # Παίρνουμε το train size από το όνομα φακέλου
    train_size = int(folder.split("_")[0].replace("train", ""))

    best_acc = None

    # -------------------------
    # ΔΙΑΒΑΣΜΑ CSV
    # -------------------------
    with open(csv_path, "r") as f:
        lines = f.readlines()[1:]

        for line in lines:
            parts = line.strip().split(",")

            model = parts[0]
            k = parts[1]
            metric = parts[2]
            acc = float(parts[3])

            # Επιλέχθηκε ως best model βάσει προηγούμενων πειραμάτων
            # (καλύτερο trade-off accuracy / time)
            # (k=3 και cosine distance)
            if model == "kNN" and k == "3" and metric == "cosine":
                best_acc = acc
                break

    # Αν βρέθηκε αποτέλεσμα, το αποθηκεύουμε
    if best_acc is not None:
        train_sizes.append(train_size)
        accuracies.append(best_acc)

# Ταξινόμηση για σωστό plotting
if len(train_sizes) > 0:
    train_sizes, accuracies = zip(*sorted(zip(train_sizes, accuracies)))
else:
    print("No data available for plotting accuracy vs dataset size")
    exit()

# ==========================
# PLOT Accuracy vs Dataset Size
# ==========================

# Σκοπός: να μελετηθεί πώς η αύξηση των δεδομένων επηρεάζει την απόδοση του kNN
# =========================================================
# ΣΗΜΕΙΩΣΗ:
# Για τη δημιουργία του διαγράμματος Accuracy vs Training Set Size,
# απαιτείται η εκτέλεση πολλαπλών πειραμάτων με διαφορετικούς
# συνδυασμούς μεγέθους συνόλου εκπαίδευσης και ελέγχου (train/test).
#
# Κάθε σημείο του διαγράμματος αντιστοιχεί σε ένα ξεχωριστό run του μοντέλου.
#
# ΣΗΜΑΝΤΙΚΟ:
# Στην παρούσα υλοποίηση μεταβάλλονται τόσο το training set όσο και το test set,
# επομένως τα αποτελέσματα δεν αποτυπώνουν αποκλειστικά την επίδραση
# του μεγέθους του training set.
# =========================================================

plt.figure(figsize=(8, 6), facecolor='white')

# Σχεδίαση καμπύλης
plt.plot(train_sizes, accuracies, marker='o')

plt.title("Accuracy vs Training Set Size (k=3, cosine)")
plt.xlabel("Training Set Size")
plt.ylabel("Accuracy")

# Grid για καλύτερη ανάγνωση
plt.grid(True, color='lightgray', linestyle='--', linewidth=0.5)

plt.tight_layout()

# Αποθήκευση τελικού γραφήματος
plt.savefig("accuracy_vs_datasize.png", dpi=300)

# Εμφάνιση
plt.show()