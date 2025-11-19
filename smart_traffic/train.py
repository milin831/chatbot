import numpy as np
import pickle
import h5py
from torch.utils.data import DataLoader
from src.data_loader import TrafficDataset
from src.train import train_model

print("📂 Loading METR-LA data...")
with h5py.File('data/metr-la/METR-LA.h5', 'r') as f:
    print("Top-level keys:", list(f.keys()))
    print("Keys inside 'df':", list(f['df'].keys()))
    speeds = f['df']['block0_values'][:] 
print("✅ Speeds loaded. Shape:", speeds.shape)

with open('data/metr-la/adj_METR-LA.pkl', 'rb') as f:
    adj = pickle.load(f, encoding='latin1')
print("✅ Adjacency matrix loaded. Type:", type(adj))

T = speeds.shape[0]
train_T = int(0.7 * T)
val_T = int(0.1 * T)
print(f"📊 Splitting data: Train={train_T}, Val={val_T}, Test={T - (train_T + val_T)}")

train_ds = TrafficDataset(speeds[:train_T], in_len=12, out_len=12)
val_ds = TrafficDataset(speeds[train_T:train_T+val_T], in_len=12, out_len=12)

train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

print("🚀 Starting model training...")
_ = train_model(train_loader, val_loader, adj, device='cpu', epochs=20)
print("✅ Training finished. Best model saved to best_model.pth")
