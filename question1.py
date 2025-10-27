import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split

class ToyDataset(Dataset):
    def __init__(self, n=800, d_in=16):
        self.X = torch.randn(n, d_in)
        w = torch.randn(d_in)
        logits = self.X @ w + 0.3*torch.randn(n)
        self.y = (logits > 0).long()

    def __len__(self): return len(self.X)
    def __getitem__(self, i): return self.X[i], self.y[i]

ds = ToyDataset()
train_len = int(0.8 * len(ds))
val_len = len(ds) - train_len
train_ds, val_ds = random_split(ds, [train_len, val_len], generator=torch.Generator().manual_seed(42))

train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=128)

class MLP(nn.Module):
    def __init__(self, d_in=16, d_hidden=32, d_out=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_out),
        )
    def forward(self, x): return self.net(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = MLP().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

def evaluate(loader):
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.numel()
            loss_sum += loss.item() * yb.size(0)
    return loss_sum/total, correct/total

for epoch in range(8):
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    val_loss, val_acc = evaluate(val_loader)
    print(f"Epoch {epoch+1}: val_loss={val_loss:.4f} val_acc={val_acc:.3f}")

with torch.no_grad():
    x_test = torch.randn(4, 16).to(device)
    probs = torch.softmax(model(x_test), dim=1)
    print("Probs:", probs.cpu().numpy())
