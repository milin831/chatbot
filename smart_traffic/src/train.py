import torch
import torch.nn as nn
import torch.optim as optim

class TrafficPredictor(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(TrafficPredictor, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        return self.fc(out)

def train_model(train_loader, val_loader, adj, device='cpu', epochs=20):
    sample_X, _ = next(iter(train_loader))
    input_size = sample_X.shape[-1]
    hidden_size = 64
    output_size = input_size

    model = TrafficPredictor(input_size, hidden_size, output_size).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    best_loss = float('inf')

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for X, Y in train_loader:
            X, Y = X.to(device), Y.to(device)
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred, Y[:, -1, :])
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_train_loss = total_loss / len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, Y in val_loader:
                X, Y = X.to(device), Y.to(device)
                pred = model(X)
                loss = criterion(pred, Y[:, -1, :])
                val_loss += loss.item()
        avg_val_loss = val_loss / len(val_loader)

        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {avg_train_loss:.6f} - Val Loss: {avg_val_loss:.6f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), 'best_model.pth')

    print('✅ Best validation loss:', best_loss)
    return model
