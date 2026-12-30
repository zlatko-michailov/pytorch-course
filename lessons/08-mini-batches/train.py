import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(7)
inputs = torch.randn(120, 2) * torch.tensor([1.0, 1000.0])
targets = inputs @ torch.tensor([[2.0], [-0.003]]) + 1
targets += 0.1 * torch.randn(120, 1)
train_x, validation_x = inputs[:90], inputs[90:]
train_y, validation_y = targets[:90], targets[90:]
mean = train_x.mean(dim=0)
scale = train_x.std(dim=0, correction=0)
scale = torch.where(scale == 0, torch.ones_like(scale), scale)
normalized_train = (train_x - mean) / scale
normalized_validation = (validation_x - mean) / scale
dataset = TensorDataset(normalized_train, train_y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)
model = nn.Linear(2, 1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
loss_function = nn.MSELoss()

for epoch in range(30):
    squared_error_sum = 0.0
    for batch_x, batch_y in loader:
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(model(batch_x), batch_y)
        loss.backward()
        optimizer.step()
        squared_error_sum += loss.item() * len(batch_x)
    if epoch == 0 or (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch + 1}: online training MSE={squared_error_sum / len(dataset):.6f}")

with torch.no_grad():
    validation_mse = loss_function(model(normalized_validation), validation_y)
    raw_weight = model.weight / scale
    raw_bias = model.bias - (raw_weight * mean).sum()
    example = torch.tensor([[0.5, -1000.0]])
    prediction = model((example - mean) / scale)

print("Input/weight/output shapes:", train_x.shape, model.weight.shape, prediction.shape)
print("Training mean:", mean.tolist(), "scale:", scale.tolist())
print("Normalized training means:", normalized_train.mean(dim=0).tolist())
print("Coefficients in original units:", raw_weight.tolist(), raw_bias.item())
print("Validation MSE:", validation_mse.item())
print("Prediction for [0.5, -1000.0]:", prediction.item())
