from pathlib import Path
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

test_generator = torch.Generator().manual_seed(8)
test_x = torch.randn(30, 2, generator=test_generator) * torch.tensor([1.0, 1000.0])
test_y = test_x @ torch.tensor([[2.0], [-0.003]]) + 1
test_y += 0.1 * torch.randn(30, 1, generator=test_generator)
normalized_test = (test_x - mean) / scale

with torch.no_grad():
    expected = model(normalized_test)
    test_mse = loss_function(expected, test_y)
    constant_test_mse = loss_function(train_y.mean().expand_as(test_y), test_y)
print("Final test MSE:", test_mse.item())
print("Constant test MSE:", constant_test_mse.item())

checkpoint_path = Path(__file__).resolve().parents[2] / "artifacts" / "09-save-and-load" / "model.pt"
checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
checkpoint = {"state": model.state_dict(), "mean": mean, "scale": scale, "features": ["reading_a", "reading_b"]}
torch.save(checkpoint, checkpoint_path)
restored_model = nn.Linear(2, 1)
loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
restored_model.load_state_dict(loaded["state"])
with torch.no_grad():
    actual = restored_model((test_x - loaded["mean"]) / loaded["scale"])
    restored_test_mse = loss_function(actual, test_y)
torch.testing.assert_close(actual, expected)
torch.testing.assert_close(restored_test_mse, test_mse)
print("Restored test MSE:", restored_test_mse.item())
print("Saved and verified:", checkpoint_path)
