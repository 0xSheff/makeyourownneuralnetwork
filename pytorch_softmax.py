import torch
import os
from torchvision import datasets, transforms
from torch.utils import data
import matplotlib.pyplot as plt

# Параметри експерименту
DATASET_NAME = "FashionMNIST"  # Змініть на "MNIST" для іншого датасету
LR = 0.1
NUM_EPOCHS = 10
BATCH_SIZE = 256
RESULTS_DIR = "pytorch_results"

# Створення папки для результатів, якщо її немає
if not os.path.exists(RESULTS_DIR):
    os.makedirs(RESULTS_DIR)


# 1. Завантаження даних
def load_data(dataset_name, batch_size):
    trans = transforms.ToTensor()
    if dataset_name == "MNIST":
        train_set = datasets.MNIST(root="../data", train=True, transform=trans, download=True)
        test_set = datasets.MNIST(root="../data", train=False, transform=trans, download=True)
    else:
        train_set = datasets.FashionMNIST(root="../data", train=True, transform=trans, download=True)
        test_set = datasets.FashionMNIST(root="../data", train=False, transform=trans, download=True)

    return (data.DataLoader(train_set, batch_size, shuffle=True),
            data.DataLoader(test_set, batch_size, shuffle=False))


train_iter, test_iter = load_data(DATASET_NAME, BATCH_SIZE)

# 2. Ініціалізація параметрів
num_inputs = 784
num_outputs = 10
W = torch.normal(0, 0.01, size=(num_inputs, num_outputs), requires_grad=True)
b = torch.zeros(num_outputs, requires_grad=True)


# 3. Модель та функції
def softmax(X):
    X_exp = torch.exp(X)
    return X_exp / X_exp.sum(1, keepdim=True)


def net(X):
    return softmax(torch.matmul(X.reshape((-1, W.shape[0])), W) + b)


def cross_entropy(y_hat, y):
    return - torch.log(y_hat[range(len(y_hat)), y])


def accuracy(y_hat, y):
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)
    cmp = y_hat.type(y.dtype) == y
    return float(cmp.type(y.dtype).sum())


def evaluate_accuracy(net, data_iter):
    metric = [0.0, 0.0]  # сума влучних передбачень, загальна кількість
    with torch.no_grad():
        for X, y in data_iter:
            metric[0] += accuracy(net(X), y)
            metric[1] += y.numel()
    return metric[0] / metric[1]


def sgd(params, lr, batch_size):
    with torch.no_grad():
        for param in params:
            param -= lr * param.grad / batch_size
            param.grad.zero_()


# 4. Цикл навчання
loss_history = []
acc_history = []

print(f"Початок навчання на датасеті: {DATASET_NAME}")
for epoch in range(NUM_EPOCHS):
    cumulative_loss = 0
    for X, y in train_iter:
        y_hat = net(X)
        l = cross_entropy(y_hat, y)
        l.sum().backward()
        sgd([W, b], LR, BATCH_SIZE)
        cumulative_loss += l.sum().item()

    epoch_loss = cumulative_loss / len(train_iter.dataset)
    epoch_acc = evaluate_accuracy(net, test_iter)
    loss_history.append(epoch_loss)
    acc_history.append(epoch_acc)
    print(f'Epoch {epoch + 1}: Loss {epoch_loss:.4f}, Accuracy {epoch_acc:.4f}')

# 5. Візуалізація та збереження результатів
fig, ax1 = plt.subplots(figsize=(10, 6))

color = 'tab:red'
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss', color=color)
ax1.plot(loss_history, color=color, label='Loss')
ax1.tick_params(axis='y', labelcolor=color)

ax2 = ax1.twinx()
color = 'tab:blue'
ax2.set_ylabel('Accuracy', color=color)
ax2.plot(acc_history, color=color, label='Accuracy')
ax2.tick_params(axis='y', labelcolor=color)

plt.title(f'Training Results: {DATASET_NAME} (LR={LR})')
fig.tight_layout()

# Збереження файлу
file_name = f"loss_acc_{DATASET_NAME}_lr{LR}.png"
save_path = os.path.join(RESULTS_DIR, file_name)
plt.savefig(save_path)
print(f"\nГрафік збережено у: {save_path}")

plt.show()