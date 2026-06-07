import os
import re
import pandas as pd
from glob import glob

# -----------------------------
# CONFIG
# -----------------------------
ACTIONS_DIR = r".\actions images"
NOACTION_DIR = r".\No action images"

ACTIONS = [
    "BackhandDrive",
    "ForehandDrive",
    "HighTossLoop",
    "LongPush",
    "ShortPlacement",
    "Smash"
]

# Regex for filenames
FILENAME_REGEX = re.compile(
    r"(?P<action>[A-Za-z]+)_(?P<rec>\d+)_(?P<seq>\d+)_(?P<phase>[012])\.jpg"
)

# Phase remapping
PHASE_MAP = {1: 1, 0: 2, 2: 3}   # prep=1, action=2, recovery=3

OUTPUT_DIR = "results_output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

import seaborn as sns
import matplotlib.pyplot as plt

def save_confusion_matrix(cm, actions, title, filename_prefix):
    # Save CSV
    df_cm = pd.DataFrame(cm, index=actions, columns=actions)
    df_cm.to_csv(os.path.join(OUTPUT_DIR, f"{filename_prefix}_confusion_matrix.csv"))

    # Save PNG
    plt.figure(figsize=(8,6))
    sns.heatmap(df_cm, annot=True, fmt="d", cmap="Blues")
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{filename_prefix}_confusion_matrix.png"))
    plt.close()


def save_classification_report(report_dict, filename_prefix):
    df = pd.DataFrame(report_dict).transpose()
    df.to_csv(os.path.join(OUTPUT_DIR, f"{filename_prefix}_classification_report.csv"))


# -----------------------------
# Helper: parse filename
# -----------------------------
def parse_filename(path):
    base = os.path.basename(path)
    m = FILENAME_REGEX.match(base)
    if not m:
        return None
    d = m.groupdict()
    d["rec"] = int(d["rec"])
    d["seq"] = int(d["seq"])
    d["phase"] = int(d["phase"])
    d["phase_mapped"] = PHASE_MAP[d["phase"]]
    d["filepath"] = path
    return d


# -----------------------------
# Step 1: Load all action frames
# -----------------------------
records = []

for p in glob(os.path.join(ACTIONS_DIR, "*.jpg")):
    meta = parse_filename(p)
    if meta is not None:
        meta["is_action"] = 1
        records.append(meta)

# -----------------------------
# Step 2: Load NoAction frames
# -----------------------------
for p in glob(os.path.join(NOACTION_DIR, "*.jpg")):
    meta = parse_filename(p)
    if meta is None:
        # If filename doesn't match pattern, still include it
        meta = {
            "action": "NoAction",
            "rec": -1,
            "seq": -1,
            "phase": -1,
            "phase_mapped": -1,
            "filepath": p
        }
    else:
        # Keep original action name from filename
        # but mark as NoAction for modelling
        meta["action"] = meta["action"]  # keep original
        meta["phase_mapped"] = -1

    meta["is_action"] = 0
    records.append(meta)

df = pd.DataFrame(records)

# -----------------------------
# Step 3: Sort action frames
# -----------------------------
df_actions = df[df["is_action"] == 1].copy()
df_actions.sort_values(
    by=["action", "rec", "seq", "phase_mapped"],
    inplace=True
)

# -----------------------------
# Step 4: Assign sequence IDs
# -----------------------------
sequence_ids = []
current_seq_id = 0

prev_action = None
prev_rec = None
prev_phase = None

for idx, row in df_actions.iterrows():
    action = row["action"]
    rec = row["rec"]
    phase = row["phase_mapped"]

    new_seq = False

    if action != prev_action:
        new_seq = True
    elif rec != prev_rec:
        new_seq = True
    elif prev_phase == 3 and phase == 1:
        new_seq = True

    if new_seq:
        current_seq_id += 1

    sequence_ids.append(current_seq_id)

    prev_action = action
    prev_rec = rec
    prev_phase = phase

df_actions["sequence_id"] = sequence_ids

# -----------------------------
# Step 5: Append NoAction frames
# -----------------------------
df_noaction = df[df["is_action"] == 0].copy()
df_noaction["sequence_id"] = -1

# -----------------------------
# Step 6: Combine and sort globally
# -----------------------------
df_final = pd.concat([df_actions, df_noaction], ignore_index=True)

df_final.sort_values(
    by=["action", "rec", "seq"],
    inplace=True
)

# -----------------------------
# Step 7: Save to CSV
# -----------------------------
output_csv = "processed_tabletennis_dataset.csv"
df_final.to_csv(output_csv, index=False)

print("CSV saved:", output_csv)
print(df_final.head(20))

import pandas as pd

CSV_PATH = "processed_tabletennis_dataset.csv"
df = pd.read_csv(CSV_PATH)

# Only true action sequences (ignore NoAction)
df_actions = df[df["is_action"] == 1].copy()

# Group by action + sequence_id
groups = df_actions.groupby(["action", "sequence_id"])
print("Number of action-sequences:", len(groups))

import cv2
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose

# ---- Joint angle helper ----
def compute_joint_angle(A, B, C):
    v1 = A - B
    v2 = C - B
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return np.nan
    cos_theta = np.dot(v1, v2) / (n1 * n2)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))

def extract_angles_from_frame(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(static_image_mode=True) as pose:
        result = pose.process(img_rgb)

    if not result.pose_landmarks:
        return None  # skip frame

    lm = result.pose_landmarks.landmark

    # Convert to numpy arrays (x,y)
    coords = np.array([[p.x, p.y] for p in lm])

    # Mid-hip for normalisation
    mid_hip = (coords[23] + coords[24]) / 2.0
    coords = coords - mid_hip

    # Define angles
    angles = {}

    # Right elbow: shoulder(12) - elbow(14) - wrist(16)
    angles["right_elbow"] = compute_joint_angle(coords[12], coords[14], coords[16])

    # Right shoulder: hip(24) - shoulder(12) - elbow(14)
    angles["right_shoulder"] = compute_joint_angle(coords[24], coords[12], coords[14])

    # Right knee: hip(24) - knee(26) - ankle(28)
    angles["right_knee"] = compute_joint_angle(coords[24], coords[26], coords[28])

    # Left elbow
    angles["left_elbow"] = compute_joint_angle(coords[11], coords[13], coords[15])

    # Left shoulder
    angles["left_shoulder"] = compute_joint_angle(coords[23], coords[11], coords[13])

    # Left knee
    angles["left_knee"] = compute_joint_angle(coords[23], coords[25], coords[27])

    return angles

def extract_angle_sequence(filepaths):
    angle_list = []

    for fp in filepaths:
        img = cv2.imread(fp)
        if img is None:
            continue

        angles = extract_angles_from_frame(img)
        if angles is not None:
            angle_list.append(angles)

    return angle_list

def plot_angle_sequence(action, seq_id, angle_list):
    if len(angle_list) == 0:
        print("No angles extracted for:", action, seq_id)
        return

    # Convert list of dicts → dict of lists
    angle_names = angle_list[0].keys()
    series = {name: [] for name in angle_names}

    for frame_angles in angle_list:
        for name, value in frame_angles.items():
            series[name].append(value)

    # Plot
    plt.figure(figsize=(10, 6))
    for name, values in series.items():
        plt.plot(values, label=name)

    plt.title(f"{action} — Sequence {seq_id}")
    plt.xlabel("Frame index")
    plt.ylabel("Angle (degrees)")
    plt.legend()
    plt.grid(True)
    plt.show()

for (action, seq_id), group in groups:
    filepaths = group["filepath"].tolist()

    print(f"Processing {action}, sequence {seq_id}, {len(filepaths)} frames")

    angle_seq = extract_angle_sequence(filepaths)

    plot_angle_sequence(action, seq_id, angle_seq)



import pandas as pd

# ----- CONFIG -----
ACTIONS = [
    "BackhandDrive",
    "ForehandDrive",
    "HightossLoop",
    "LongPush",
    "ShortPlacement",
    "Smash",
]

ACTION_TO_IDX = {a: i for i, a in enumerate(ACTIONS)}

CSV_PATH = "processed_tabletennis_dataset.csv"
df = pd.read_csv(CSV_PATH)

# Only true action sequences
df_actions = df[df["is_action"] == 1].copy()

# Group by action + sequence_id
groups = df_actions.groupby(["action", "sequence_id"])
print("Number of action-sequences:", len(groups))

import mediapipe as mp

mp_pose = mp.solutions.pose

def compute_joint_angle(A, B, C):
    v1 = A - B
    v2 = C - B
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 == 0 or n2 == 0:
        return np.nan
    cos_theta = np.dot(v1, v2) / (n1 * n2)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))

def extract_pose_vector(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    with mp_pose.Pose(static_image_mode=True) as pose:
        result = pose.process(img_rgb)

    if not result.pose_landmarks:
        # Return a zero vector if pose fails
        return np.zeros(33*2 + 6, dtype=np.float32)

    lm = result.pose_landmarks.landmark
    coords = np.array([[p.x, p.y] for p in lm])

    # Normalise by mid-hip
    mid_hip = (coords[23] + coords[24]) / 2.0
    coords = coords - mid_hip

    # Compute angles
    angles = []

    # Right elbow
    angles.append(compute_joint_angle(coords[12], coords[14], coords[16]))
    # Right shoulder
    angles.append(compute_joint_angle(coords[24], coords[12], coords[14]))
    # Right knee
    angles.append(compute_joint_angle(coords[24], coords[26], coords[28]))

    # Left elbow
    angles.append(compute_joint_angle(coords[11], coords[13], coords[15]))
    # Left shoulder
    angles.append(compute_joint_angle(coords[23], coords[11], coords[13]))
    # Left knee
    angles.append(compute_joint_angle(coords[23], coords[25], coords[27]))

    angles = np.array(angles, dtype=np.float32)

    # Final pose vector = flattened coords + angles
    pose_vec = np.concatenate([coords.flatten(), angles], axis=0)
    return pose_vec

def build_pose_sequences_from_csv(df, seq_len=50):
    """
    Returns:
        sequences: list of (pose_tensor, label)
        D_pose: dimensionality of pose vector
    """
    sequences = []

    groups = df[df["is_action"] == 1].groupby(["action", "sequence_id"])

    for (action, seq_id), group in groups:
        filepaths = group["filepath"].tolist()

        pose_list = []
        for fp in filepaths:
            img = cv2.imread(fp)
            if img is None:
                continue
            pose_vec = extract_pose_vector(img)
            pose_list.append(pose_vec)

        if len(pose_list) == 0:
            continue

        pose_arr = np.stack(pose_list, axis=0)  # (T, D_pose)

        # Pad or trim to seq_len
        T, D = pose_arr.shape
        if T < seq_len:
            pad = np.zeros((seq_len - T, D), dtype=np.float32)
            pose_arr = np.concatenate([pose_arr, pad], axis=0)
        else:
            pose_arr = pose_arr[:seq_len]

        label = ACTION_TO_IDX[action]
        sequences.append((pose_arr, label))

    return sequences, D

import torch
from torch.utils.data import Dataset

class PoseSequenceDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        pose_arr, label = self.sequences[idx]
        pose_tensor = torch.from_numpy(pose_arr).float()  # (T, D_pose)
        label = torch.tensor(label, dtype=torch.long)
        return pose_tensor, label

from sklearn.model_selection import train_test_split

sequences, D_pose = build_pose_sequences_from_csv(df, seq_len=50)

# For pose sequences
pose_labels_all = [label for (_, label) in sequences]

train_seq, val_seq = train_test_split(
    sequences,
    test_size=0.2,
    shuffle=True,
    stratify=pose_labels_all
)

train_ds = PoseSequenceDataset(train_seq)
val_ds = PoseSequenceDataset(val_seq)

from torch.utils.data import DataLoader

train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

print("Train sequences:", len(train_ds))
print("Val sequences:", len(val_ds))
print("Pose vector dimension:", D_pose)


import torch
import torch.nn as nn
import numpy as np

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=500):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # (max_len, 1, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        """
        x: (T, B, D)
        """
        T = x.size(0)
        return x + self.pe[:T]


class PoseTransformerModel(nn.Module):
    def __init__(self, num_classes, d_model, n_heads=4,
                 num_layers=2, ff_dim=512, dropout=0.1):
        super().__init__()

        self.d_model = d_model

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=False  # we use (T, B, D)
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.pos_enc = PositionalEncoding(d_model)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, pose_seq):
        """
        pose_seq: (B, T, D_pose)
        """
        B, T, D = pose_seq.shape

        # (T, B, D)
        x = pose_seq.permute(1, 0, 2)

        # positional encoding
        x = self.pos_enc(x)

        # transformer
        encoded = self.transformer(x)      # (T, B, D)

        # temporal mean pooling
        video_repr = encoded.mean(dim=0)  # (B, D)

        logits = self.classifier(video_repr)  # (B, num_classes)
        return logits

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

num_classes = len(ACTION_TO_IDX)  # 7 (6 actions + NoAction if you include it)
pose_model = PoseTransformerModel(
    num_classes=num_classes,
    d_model=D_pose,        # from your dataset build step
    n_heads=4,
    num_layers=2,
    ff_dim=512,
    dropout=0.1
).to(DEVICE)

optimizer = torch.optim.Adam(pose_model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()

def train_one_epoch(model, loader, optimizer, loss_fn, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, labels in loader:
        inputs = inputs.to(device)   # (B, T, D_pose)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(inputs)
        loss = loss_fn(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for inputs, labels in loader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        logits = model(inputs)
        loss = loss_fn(logits, labels)

        total_loss += loss.item() * labels.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += labels.size(0)

    return total_loss / total_samples, total_correct / total_samples

pose_val_acc = None  # <-- define before training

best_pose_val_acc = 0.0

pose_train_losses = []
pose_val_losses = []
pose_train_accs = []
pose_val_accs = []

for epoch in range(50):
    train_loss, train_acc = train_one_epoch(
        pose_model, train_loader, optimizer, loss_fn, DEVICE
    )
    val_loss, val_acc = evaluate(
        pose_model, val_loader, loss_fn, DEVICE
    )

    pose_val_acc = val_acc  # <-- store last epoch's val accuracy
    
    if val_acc > best_pose_val_acc:
        best_pose_val_acc = val_acc
    
    pose_train_losses.append(train_loss)
    pose_val_losses.append(val_loss)
    pose_train_accs.append(train_acc)
    pose_val_accs.append(val_acc)

    print(f"[POSE] Epoch {epoch}: "
          f"train_loss={train_loss:.4f}, train_acc={train_acc:.3f}, "
          f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}")


import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np

IMG_SIZE = 224
SEQ_LEN = 50

rgb_transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225])
])

def build_rgb_sequences_from_csv(df, seq_len=SEQ_LEN):
    sequences = []

    groups = df[df["is_action"] == 1].groupby(["action", "sequence_id"])

    for (action, seq_id), group in groups:
        filepaths = group["filepath"].tolist()

        frames = []
        for fp in filepaths:
            img = Image.open(fp).convert("RGB")
            img = rgb_transform(img)
            frames.append(img)

        if len(frames) == 0:
            continue

        # Stack into (T, C, H, W)
        frames = torch.stack(frames, dim=0)

        # Pad or trim
        T_len = frames.shape[0]
        if T_len < seq_len:
            pad = torch.zeros(seq_len - T_len, 3, IMG_SIZE, IMG_SIZE)
            frames = torch.cat([frames, pad], dim=0)
        else:
            frames = frames[:seq_len]

        label = ACTION_TO_IDX[action]
        sequences.append((frames, label))

    return sequences

from torch.utils.data import Dataset

class RGBSequenceDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        frames, label = self.sequences[idx]
        return frames, torch.tensor(label, dtype=torch.long)

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

rgb_sequences = build_rgb_sequences_from_csv(df)

# For RGB sequences
rgb_labels_all = [label for (_, label) in rgb_sequences]

train_rgb, val_rgb = train_test_split(
    rgb_sequences,
    test_size=0.2,
    shuffle=True,
    stratify=rgb_labels_all
)

train_ds_rgb = RGBSequenceDataset(train_rgb)
val_ds_rgb = RGBSequenceDataset(val_rgb)

train_loader_rgb = DataLoader(train_ds_rgb, batch_size=8, shuffle=True)
val_loader_rgb = DataLoader(val_ds_rgb, batch_size=8, shuffle=False)

print("RGB train sequences:", len(train_ds_rgb))
print("RGB val sequences:", len(val_ds_rgb))

from torchvision.models import mobilenet_v2
import torch.nn as nn

class RGBTransformerModel(nn.Module):
    def __init__(self, num_classes, d_model=1280,
                 n_heads=4, num_layers=2, ff_dim=2048, dropout=0.1):
        super().__init__()

        backbone = mobilenet_v2(pretrained=True)
        self.feature_extractor = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=False
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.pos_enc = PositionalEncoding(d_model)

        self.classifier = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, num_classes)
        )

    def forward(self, video):
        """
        video: (B, T, C, H, W)
        """
        B, T, C, H, W = video.shape
        video = video.view(B*T, C, H, W)

        feats = self.feature_extractor(video)
        feats = self.pool(feats).squeeze(-1).squeeze(-1)  # (B*T, 1280)

        feats = feats.view(B, T, -1)                      # (B, T, D)
        feats = feats.permute(1, 0, 2)                    # (T, B, D)

        feats = self.pos_enc(feats)
        encoded = self.transformer(feats)

        video_repr = encoded.mean(dim=0)                  # (B, D)
        logits = self.classifier(video_repr)
        return logits

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

rgb_model = RGBTransformerModel(
    num_classes=len(ACTION_TO_IDX)
).to(DEVICE)

optimizer_rgb = torch.optim.Adam(rgb_model.parameters(), lr=1e-4)
loss_fn = nn.CrossEntropyLoss()


rgb_val_acc = None  # <-- define before training

best_rgb_val_acc = 0.0

rgb_train_losses = []
rgb_val_losses = []
rgb_train_accs = []
rgb_val_accs = []
    
for epoch in range(10):
    train_loss, train_acc = train_one_epoch(
        rgb_model, train_loader_rgb, optimizer_rgb, loss_fn, DEVICE
    )
    val_loss, val_acc = evaluate(
        rgb_model, val_loader_rgb, loss_fn, DEVICE
    )

    rgb_val_acc = val_acc  # <-- store last epoch's val accuracy
    
    if val_acc > best_rgb_val_acc:
        best_rgb_val_acc = val_acc

    rgb_train_losses.append(train_loss)
    rgb_val_losses.append(val_loss)
    rgb_train_accs.append(train_acc)
    rgb_val_accs.append(val_acc)


    print(f"[RGB] Epoch {epoch}: "
          f"train_loss={train_loss:.4f}, train_acc={train_acc:.3f}, "
          f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}")


print("Final Pose Val Accuracy:", pose_val_acc)
print("Final RGB Val Accuracy:", rgb_val_acc)

print("Best Pose Val Accuracy:", best_pose_val_acc)
print("Best RGB Val Accuracy:", best_rgb_val_acc)

#%%
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def get_predictions(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            preds = logits.argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    return np.array(all_labels), np.array(all_preds)

pose_labels, pose_preds = get_predictions(pose_model, val_loader, DEVICE)
print(pose_labels)
print(pose_preds)
cm_pose = confusion_matrix(pose_labels, pose_preds)

plt.figure(figsize=(8,6))
sns.heatmap(cm_pose, annot=True, fmt="d",
            xticklabels=ACTIONS, yticklabels=ACTIONS, cmap="Blues")
plt.title("Pose Model Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

rgb_labels, rgb_preds = get_predictions(rgb_model, val_loader_rgb, DEVICE)
print(rgb_labels)
print(rgb_preds)
cm_rgb = confusion_matrix(rgb_labels, rgb_preds)

save_confusion_matrix(cm_pose, ACTIONS, "Pose Model Confusion Matrix", "pose")
save_confusion_matrix(cm_rgb, ACTIONS, "RGB Model Confusion Matrix", "rgb")


plt.figure(figsize=(8,6))
sns.heatmap(cm_rgb, annot=True, fmt="d",
            xticklabels=ACTIONS, yticklabels=ACTIONS, cmap="Greens")
plt.title("RGB Model Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.show()

from sklearn.metrics import classification_report

print("POSE MODEL REPORT")
print(classification_report(
    pose_labels,
    pose_preds,
    labels=list(range(len(ACTIONS))),
    target_names=ACTIONS,
    zero_division=0
))

print("RGB MODEL REPORT")
print(classification_report(
    rgb_labels,
    rgb_preds,
    labels=list(range(len(ACTIONS))),
    target_names=ACTIONS,
    zero_division=0
))


import pandas as pd

pose_report = classification_report(pose_labels, pose_preds, target_names=ACTIONS, output_dict=True)
# pose_report = classification_report(
#     pose_labels,
#     pose_preds,
#     labels=list(range(len(ACTIONS))),
#     target_names=ACTIONS,
#     zero_division=0
# )

rgb_report  = classification_report(rgb_labels, rgb_preds, target_names=ACTIONS, output_dict=True)
# rgb_report = classification_report(
#     rgb_labels,
#     rgb_preds,
#     labels=list(range(len(ACTIONS))),
#     target_names=ACTIONS,
#     zero_division=0
# )

save_classification_report(pose_report, "pose")
save_classification_report(rgb_report, "rgb")

rows = []
for action in ACTIONS:
    rows.append({
        "Action": action,
        "Pose_F1": pose_report[action]["f1-score"],
        "RGB_F1": rgb_report[action]["f1-score"],
        "Better": "Pose" if pose_report[action]["f1-score"] > rgb_report[action]["f1-score"] else "RGB"
    })

df_compare = pd.DataFrame(rows)
print(df_compare)

df_compare.to_csv(os.path.join(OUTPUT_DIR, "pose_vs_rgb_f1_comparison.csv"), index=False)



def plot_training_curves(train_losses, val_losses, train_accs, val_accs, title, filename_prefix):
    epochs = range(len(train_losses))

    plt.figure(figsize=(12,5))

    plt.subplot(1,2,1)
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.title(title + " — Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(epochs, train_accs, label="Train Acc")
    plt.plot(epochs, val_accs, label="Val Acc")
    plt.title(title + " — Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"{filename_prefix}_training_curves.png"))
    plt.close()



plot_training_curves(pose_train_losses, pose_val_losses,
                     pose_train_accs, pose_val_accs,
                     "Pose Transformer", "pose")

plot_training_curves(rgb_train_losses, rgb_val_losses,
                     rgb_train_accs, rgb_val_accs,
                     "RGB Transformer", "rgb")


import time

def benchmark_model(model, sample_batch, device, repeats=20):
    model.eval()
    sample_batch = sample_batch.to(device)

    # Warmup
    for _ in range(5):
        _ = model(sample_batch)

    start = time.time()
    for _ in range(repeats):
        _ = model(sample_batch)
    end = time.time()

    avg_time = (end - start) / repeats
    return avg_time


# Take one batch from each loader
pose_sample, _ = next(iter(val_loader))
rgb_sample, _  = next(iter(val_loader_rgb))

pose_latency = benchmark_model(pose_model, pose_sample, DEVICE)
rgb_latency  = benchmark_model(rgb_model, rgb_sample, DEVICE)

print("Pose model latency per batch:", pose_latency, "seconds")
print("RGB model latency per batch:", rgb_latency, "seconds")

latency_df = pd.DataFrame({
    "Model": ["Pose", "RGB"],
    "Latency_per_batch_sec": [pose_latency, rgb_latency]
})

latency_df.to_csv(os.path.join(OUTPUT_DIR, "latency_results.csv"), index=False)

pd.DataFrame({
    "true": pose_labels,
    "pred": pose_preds
}).to_csv(os.path.join(OUTPUT_DIR, "pose_predictions.csv"), index=False)

pd.DataFrame({
    "true": rgb_labels,
    "pred": rgb_preds
}).to_csv(os.path.join(OUTPUT_DIR, "rgb_predictions.csv"), index=False)

with open(os.path.join(OUTPUT_DIR, "final_accuracies.txt"), "w") as f:
    f.write(f"Final Pose Val Accuracy: {pose_val_acc}\n")
    f.write(f"Best Pose Val Accuracy: {best_pose_val_acc}\n")
    f.write(f"Final RGB Val Accuracy: {rgb_val_acc}\n")
    f.write(f"Best RGB Val Accuracy: {best_rgb_val_acc}\n")
