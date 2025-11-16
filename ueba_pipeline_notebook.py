# UEBA Pipeline Notebook (converted to runnable notebook-style Python file)
# Cells are separated with # %% markers so this file can be opened as a Jupyter notebook in editors
# (e.g., VS Code, JupyterLab) or executed as a script. It provides dataset simulation, preprocessing,
# sessionization, feature construction, seq + graph encoders (simplified), fusion, scoring, and viz.

# %%
"""
Cell 1: Imports & Configuration
"""
import os
import math
import random
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             precision_recall_curve, average_precision_score, confusion_matrix)

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# Optional: PyG imports
try:
    from torch_geometric.data import Data as GeomData
    from torch_geometric.nn import SAGEConv
    PYG_AVAILABLE = True
except Exception:
    PYG_AVAILABLE = False

# Reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)
torch.manual_seed(SEED)

# Configuration (small sizes for notebook/demo)
USE_REAL_DATA = False
DATA_DIR = "./cert_csvs"
FIXED_WINDOW_MINUTES = 30
ACTIVITY_GAP_MINUTES = 15
EMB_ACTIVITY = 32
EMB_RESOURCE = 64
NUMERIC_PROJ = 16
SEQ_EMB_DIM = 128
GRAPH_EMB_DIM = 64
FUSION_DIM = 64
BATCH_SIZE = 32
EPOCHS = 5
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

# %%
"""
Cell 2: Data simulation / loading helpers
"""
import pandas as pd
from datetime import datetime, timedelta


def simulate_multi_source(num_users=100, days=14):
    rng = np.random.RandomState(SEED)
    users = [f"U{1000+i}" for i in range(num_users)]
    base = pd.Timestamp("2021-01-01")

    def rand_times(n):
        secs = rng.randint(0, days * 24 * 3600, size=n)
        return [base + pd.Timedelta(int(s), unit='s') for s in secs]

    # produce small datasets
    logon = pd.DataFrame({
        "date": rand_times(num_users * 5),
        "user": rng.choice(users, size=num_users * 5),
        "activity": rng.choice(["Logon", "Logoff"], size=num_users * 5),
        "pc": rng.choice([f"PC-{i}" for i in range(50)], size=num_users * 5)
    })

    file_e = pd.DataFrame({
        "date": rand_times(num_users * 20),
        "user": rng.choice(users, size=num_users * 20),
        "activity": rng.choice(["File Read", "File Write", "File Copy"], size=num_users * 20),
        "resource": rng.choice([f"file_{i}.docx" for i in range(200)], size=num_users * 20),
        "bytes": rng.randint(0, 200000, size=num_users * 20)
    })

    email = pd.DataFrame({
        "date": rand_times(num_users * 4),
        "user": rng.choice(users, size=num_users * 4),
        "activity": rng.choice(["Email Send", "Email Receive"], size=num_users * 4),
        "resource": rng.choice([f"ext{i}@mail.com" for i in range(50)], size=num_users * 4),
        "bytes": rng.randint(0, 50000, size=num_users * 4)
    })

    device = pd.DataFrame({
        "date": rand_times(num_users * 3),
        "user": rng.choice(users, size=num_users * 3),
        "activity": rng.choice(["USB Insert", "USB Remove"], size=num_users * 3),
        "resource": rng.choice([f"USB-{i}" for i in range(100)], size=num_users * 3),
        "bytes": rng.randint(0, 200000, size=num_users * 3)
    })

    http = pd.DataFrame({
        "date": rand_times(num_users * 6),
        "user": rng.choice(users, size=num_users * 6),
        "activity": "Web",
        "resource": rng.choice(["example.com", "sensitive-site.com", "news.com"], size=num_users * 6),
        "bytes": rng.randint(0, 50000, size=num_users * 6)
    })

    return {"logon": logon, "file": file_e, "email": email, "device": device, "http": http}

# load or simulate
if USE_REAL_DATA and os.path.exists(DATA_DIR):
    # implement loading if needed
    raise NotImplementedError("Real data loading not configured in this notebook")
else:
    sources = simulate_multi_source(num_users=120, days=21)

# quick inspect
print({k: len(v) for k, v in sources.items()})

# %%
"""
Cell 3: Merge & sessionize (activity-gap)
"""

def merge_and_sort_sources(sources: dict) -> pd.DataFrame:
    rows = []
    for src, df in sources.items():
        for _, r in df.iterrows():
            rows.append({
                "date": r['date'],
                "user": r['user'],
                "activity": r.get('activity', None),
                "resource": r.get('resource', None),
                "bytes": int(r.get('bytes', 0)) if not pd.isna(r.get('bytes', 0)) else 0,
                "src": src
            })
    events = pd.DataFrame(rows)
    events.sort_values('date', inplace=True)
    events.reset_index(drop=True, inplace=True)
    return events


events = merge_and_sort_sources(sources)
print('Total events:', len(events))

# Activity-gap sessionization
from collections import defaultdict

def sessionize_activity_gap(events: pd.DataFrame, gap_minutes=15):
    sessions = defaultdict(list)
    gap = pd.Timedelta(gap_minutes, unit='m')
    for user, g in events.groupby('user'):
        g = g.sort_values('date')
        current = []
        last_t = None
        for _, r in g.iterrows():
            t = r['date']
            if last_t is None:
                current = [r.to_dict()]
            else:
                if t - last_t <= gap:
                    current.append(r.to_dict())
                else:
                    sessions[user].append(current)
                    current = [r.to_dict()]
            last_t = t
        if current:
            sessions[user].append(current)
    return sessions

sessions = sessionize_activity_gap(events, gap_minutes=ACTIVITY_GAP_MINUTES)
# flatten to list
session_list = []
for u, sl in sessions.items():
    for s in sl:
        session_list.append({"user": u, "start": s[0]['date'], "end": s[-1]['date'], "events": s})
print('Total sessions:', len(session_list))

# show a sample session
session_list[:2]

# %%
"""
Cell 4: Build vocabs and event vectors
"""
class Vocab:
    def __init__(self, min_freq=1):
        self.freq = defaultdict(int)
        self.idx = {"<PAD>": 0, "<UNK>": 1}
        self.min_freq = min_freq

    def add(self, token):
        self.freq[token] += 1

    def build(self, min_freq=None):
        if min_freq is None:
            min_freq = self.min_freq
        i = max(self.idx.values()) + 1
        for tok, c in self.freq.items():
            if tok in self.idx:
                continue
            if c >= min_freq:
                self.idx[tok] = i
                i += 1

    def lookup(self, token):
        return self.idx.get(token, self.idx["<UNK>"])

# build
act_vocab = Vocab(); res_vocab = Vocab()
for s in session_list:
    for e in s['events']:
        act_vocab.add(e['activity'] if e['activity'] is not None else '<NA>')
        if e.get('resource') is not None:
            res_vocab.add(str(e.get('resource')))
act_vocab.build(); res_vocab.build()
print('act vocab size', len(act_vocab.idx), 'res vocab size', len(res_vocab.idx))

# Convert events to vectors
import math

def event_to_vector(e):
    act_id = act_vocab.lookup(e.get('activity', '<NA>'))
    res_id = res_vocab.lookup(str(e.get('resource')) if e.get('resource') is not None else '<PAD>')
    bytes_ = e.get('bytes', 0)
    numeric = [math.log1p(bytes_), pd.to_datetime(e['date']).hour]
    return {"act_id": act_id, "res_id": res_id, "numeric": numeric, "ts": pd.to_datetime(e['date']), "raw": e}

for s in session_list[:2]:
    s['events_vec'] = [event_to_vector(e) for e in s['events']]

# aggregated features
for s in session_list:
    s['num_files'] = sum(1 for e in s['events'] if e['src'] == 'file')
    s['total_bytes'] = sum(int(e.get('bytes', 0)) for e in s['events'])
    s['num_emails'] = sum(1 for e in s['events'] if e['src'] == 'email')

# inspect one
session_list[0]

# %%
"""
Cell 5: Dataset and DataLoader
"""
class SessionDataset(Dataset):
    def __init__(self, sessions, max_len=64):
        self.sessions = sessions
        self.max_len = max_len

    def __len__(self):
        return len(self.sessions)

    def __getitem__(self, idx):
        s = self.sessions[idx]
        acts = [ev['act_id'] for ev in s['events_vec']]
        ress = [ev['res_id'] for ev in s['events_vec']]
        nums = [ev['numeric'] for ev in s['events_vec']]
        L = len(acts)
        if L == 0:
            acts = [0]; ress=[0]; nums=[[0.0,0.0]]; mask=[1]
        if L > self.max_len:
            acts = acts[:self.max_len]; ress = ress[:self.max_len]; nums = nums[:self.max_len]; mask=[1]*self.max_len
        else:
            pad = self.max_len - L
            acts = acts + [0]*pad
            ress = ress + [0]*pad
            nums = nums + [[0.0,0.0]]*pad
            mask = [1]*L + [0]*pad
        acts = torch.tensor(acts, dtype=torch.long)
        ress = torch.tensor(ress, dtype=torch.long)
        nums = torch.tensor(nums, dtype=torch.float)
        mask = torch.tensor(mask, dtype=torch.float)
        agg = torch.tensor([s['num_files'], s['total_bytes'], s['num_emails']], dtype=torch.float)
        # label synthetic
        label = 1 if random.random() < 0.03 else 0
        return {"acts": acts, "ress": ress, "nums": nums, "mask": mask, "agg": agg, "label": label}

# split sessions (time-based)
session_list_sorted = sorted(session_list, key=lambda x: x['start'])
N = len(session_list_sorted)
n_train = int(0.6 * N); n_val = int(0.2 * N)
train = session_list_sorted[:n_train]
val = session_list_sorted[n_train:n_train+n_val]
test = session_list_sorted[n_train+n_val:]
train_ds = SessionDataset(train); val_ds = SessionDataset(val); test_ds = SessionDataset(test)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)
print('splits', len(train), len(val), len(test))

# %%
"""
Cell 6: Sequence encoders (LSTM + Transformer option)
"""
class SeqEncoderLSTM(nn.Module):
    def __init__(self, n_act, n_res, emb_act=EMB_ACTIVITY, emb_res=EMB_RESOURCE, num_proj=NUMERIC_PROJ, hidden=SEQ_EMB_DIM):
        super().__init__()
        self.act_emb = nn.Embedding(n_act, emb_act, padding_idx=0)
        self.res_emb = nn.Embedding(n_res, emb_res, padding_idx=0)
        self.num_proj = nn.Linear(2, num_proj)
        self.lstm = nn.LSTM(emb_act+emb_res+num_proj, hidden_size=hidden//2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(hidden, hidden)

    def forward(self, acts, ress, nums, mask):
        a = self.act_emb(acts)
        r = self.res_emb(ress)
        n = self.num_proj(nums)
        x = torch.cat([a, r, n], dim=-1)
        out, _ = self.lstm(x)
        mask = mask.unsqueeze(-1)
        out = out * mask
        s = out.sum(dim=1) / (mask.sum(dim=1) + 1e-8)
        s = self.out(s)
        return s

# Instantiate one
seq_enc = SeqEncoderLSTM(len(act_vocab.idx), len(res_vocab.idx)).to(DEVICE)
print(seq_enc)

# %%
"""
Cell 7: Simple Graph Encoder fallback (aggregate features) or GraphSAGE if PyG available
"""
if PYG_AVAILABLE:
    class GraphSAGEEncoder(nn.Module):
        def __init__(self, in_dim, hidden=GRAPH_EMB_DIM, num_layers=2):
            super().__init__()
            self.convs = nn.ModuleList([SAGEConv(in_dim if i==0 else hidden, hidden) for i in range(num_layers)])
            self.act = nn.ReLU()
        def forward(self, x, edge_index):
            h = x
            for conv in self.convs:
                h = conv(h, edge_index)
                h = self.act(h)
            return h
    graph_enc = GraphSAGEEncoder(in_dim=GRAPH_EMB_DIM).to(DEVICE)
else:
    # fallback: small MLP to project aggregated features
    class GraphFallback(nn.Module):
        def __init__(self, in_dim=3, out_dim=GRAPH_EMB_DIM):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(), nn.Linear(out_dim, out_dim))
        def forward(self, x):
            return self.net(x)
    graph_enc = GraphFallback().to(DEVICE)

# %%
"""
Cell 8: Fusion, Decoder, optimizer
"""
class FusionModule(nn.Module):
    def __init__(self, seq_dim, graph_dim, out_dim=FUSION_DIM):
        super().__init__()
        self.ws = nn.Linear(seq_dim, out_dim)
        self.wg = nn.Linear(graph_dim, out_dim)
        self.gate = nn.Linear(out_dim*2, out_dim)
        self.sig = nn.Sigmoid()
        self.out = nn.Linear(out_dim, out_dim)
    def forward(self, s, g):
        sp = self.ws(s); gp = self.wg(g)
        m = self.sig(self.gate(torch.cat([sp, gp], dim=-1)))
        h = m * sp + (1 - m) * gp
        return self.out(h), m

fusion = FusionModule(SEQ_EMB_DIM, GRAPH_EMB_DIM).to(DEVICE)
decoder = nn.Sequential(nn.Linear(FUSION_DIM, FUSION_DIM//2), nn.ReLU(), nn.Linear(FUSION_DIM//2, FUSION_DIM)).to(DEVICE)
optimizer = torch.optim.AdamW(list(seq_enc.parameters()) + list(graph_enc.parameters()) + list(fusion.parameters()) + list(decoder.parameters()), lr=LR)

# %%
"""
Cell 9: Training loop (simple reconstruction objective)
"""
def train_epoch(loader):
    seq_enc.train(); graph_enc.train(); fusion.train(); decoder.train()
    total = 0.0
    for batch in loader:
        acts = batch['acts'].to(DEVICE)
        ress = batch['ress'].to(DEVICE)
        nums = batch['nums'].to(DEVICE)
        mask = batch['mask'].to(DEVICE)
        agg = batch['agg'].to(DEVICE)
        # seq embedding
        s = seq_enc(acts, ress, nums, mask)
        # graph embedding (fallback uses agg)
        if PYG_AVAILABLE:
            # here you'd map user->node and gather node embeddings; simplified: use agg proj
            g = agg.to(DEVICE)
            if g.size(1) != GRAPH_EMB_DIM:
                g = torch.nn.functional.pad(g, (0, GRAPH_EMB_DIM - g.size(1)), 'constant', 0)
        else:
            g = graph_enc(agg.to(DEVICE))
        h, gate = fusion(s, g)
        h_hat = decoder(h)
        loss = torch.mean((h - h_hat) ** 2)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        total += loss.item()
    return total / len(loader)

for ep in range(1, EPOCHS+1):
    tr_loss = train_epoch(train_loader)
    print(f"Epoch {ep} train_loss={tr_loss:.6f}")

# %%
"""
Cell 10: Build GMM on train fused embeddings and evaluate on test set
"""
# collect train fused embeddings
seq_enc.eval(); graph_enc.eval(); fusion.eval(); decoder.eval()
train_h = []
with torch.no_grad():
    for batch in train_loader:
        acts = batch['acts'].to(DEVICE)
        ress = batch['ress'].to(DEVICE)
        nums = batch['nums'].to(DEVICE)
        mask = batch['mask'].to(DEVICE)
        agg = batch['agg'].to(DEVICE)
        s = seq_enc(acts, ress, nums, mask)
        if PYG_AVAILABLE:
            g = agg.to(DEVICE); g = torch.nn.functional.pad(g, (0, GRAPH_EMB_DIM - g.size(1)), 'constant', 0)
        else:
            g = graph_enc(agg.to(DEVICE))
        h, gate = fusion(s, g)
        train_h.append(h.cpu().numpy())
train_h = np.vstack(train_h)
print('train_h shape', train_h.shape)

# fit GMM
gmm = GaussianMixture(n_components=8, random_state=SEED)
gmm.fit(train_h)

# score test set
scores = []
labels = []
with torch.no_grad():
    for batch in test_loader:
        acts = batch['acts'].to(DEVICE)
        ress = batch['ress'].to(DEVICE)
        nums = batch['nums'].to(DEVICE)
        mask = batch['mask'].to(DEVICE)
        agg = batch['agg'].to(DEVICE)
        s = seq_enc(acts, ress, nums, mask)
        if PYG_AVAILABLE:
            g = agg.to(DEVICE); g = torch.nn.functional.pad(g, (0, GRAPH_EMB_DIM - g.size(1)), 'constant', 0)
        else:
            g = graph_enc(agg.to(DEVICE))
        h, gate = fusion(s, g)
        h_np = h.cpu().numpy()
        # negative log-likelihood as anomaly score
        ll = gmm.score_samples(h_np)
        anom = -ll
        scores.extend(anom.tolist())
        labels.extend(batch['label'])

scores = np.array(scores); labels = np.array(labels)
# threshold at top 3% (since we used 3% synthetic)
thr = np.percentile(scores, 97)
preds = (scores >= thr).astype(int)
acc = accuracy_score(labels, preds)
prec = precision_score(labels, preds, zero_division=0)
rec = recall_score(labels, preds, zero_division=0)
f1 = f1_score(labels, preds, zero_division=0)
print(f"Test Acc={acc:.3f} Prec={prec:.3f} Rec={rec:.3f} F1={f1:.3f}")

# %%
"""
Cell 11: Plots (ROC/PR/Accuracy curves and training visualization)
"""
from sklearn.metrics import roc_curve, auc

# ROC curve
try:
    fpr, tpr, _ = roc_curve(labels, -scores)  # invert if needed
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6,4)); plt.plot(fpr, tpr, label=f'AUC={roc_auc:.3f}'); plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC Curve'); plt.grid(True); plt.legend(); plt.show()
except Exception as e:
    print('ROC skipped', e)

# Precision-Recall
try:
    precs, recs, _ = precision_recall_curve(labels, -scores)
    ap = average_precision_score(labels, -scores)
    plt.figure(figsize=(6,4)); plt.plot(recs, precs, label=f'AP={ap:.3f}'); plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('Precision-Recall'); plt.grid(True); plt.legend(); plt.show()
except Exception as e:
    print('PR skipped', e)

# histogram of anomaly scores
plt.figure(figsize=(6,4)); plt.hist(scores[labels==0], bins=50, alpha=0.6, label='normal'); plt.hist(scores[labels==1], bins=50, alpha=0.6, label='anomalous'); plt.legend(); plt.title('Anomaly Score Distribution'); plt.show()

# %%
"""
Cell 12: Simple explainability: gate distribution
"""
# collect gates on test set
gates = []
with torch.no_grad():
    for batch in test_loader:
        acts = batch['acts'].to(DEVICE)
        ress = batch['ress'].to(DEVICE)
        nums = batch['nums'].to(DEVICE)
        mask = batch['mask'].to(DEVICE)
        agg = batch['agg'].to(DEVICE)
        s = seq_enc(acts, ress, nums, mask)
        if PYG_AVAILABLE:
            g = agg.to(DEVICE); g = torch.nn.functional.pad(g, (0, GRAPH_EMB_DIM - g.size(1)), 'constant', 0)
        else:
            g = graph_enc(agg.to(DEVICE))
        h, gate = fusion(s, g)
        gates.append(gate.cpu().numpy())

gates = np.vstack(gates)
plt.figure(figsize=(6,4)); plt.boxplot(gates, vert=False); plt.title('Fusion gate distribution (per-dim)'); plt.show()

print('Notebook cells executed. You can modify hyperparameters, swap encoders, or plug real CERT CSVs.')
