"""수업 ActionMLP의 은닉층을 유지하고 영상별 검증 Macro-F1으로 가중치를 선정한다."""
import math
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .common import LABELS, OUT, ROOT, save_csv, save_json

BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 0.001
SEED = 42


class ActionMLP(nn.Module):
    def __init__(self, input_size=30*99, num_classes=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(), nn.Linear(input_size, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


class ActionGRU(nn.Module):
    def __init__(self, features=198):
        super().__init__()
        self.gru = nn.GRU(features, 64, num_layers=1, batch_first=True)
        self.head = nn.Linear(64, len(LABELS))

    def forward(self, x):
        _, hidden = self.gru(x)
        return self.head(hidden[-1])


def make_model(mode, shape):
    times, features = shape
    if mode == "gru":
        return ActionGRU(features)
    return ActionMLP(input_size=times*features, num_classes=len(LABELS))


def metrics(truth, pred):
    cm = np.zeros((len(LABELS), len(LABELS)), dtype=int)
    np.add.at(cm, (truth, pred), 1)
    f1 = 2 * cm.diagonal() / np.maximum(cm.sum(axis=0)+cm.sum(axis=1), 1)
    return dict(correct=int(cm.trace()), total=int(cm.sum()), accuracy=float(cm.trace()/cm.sum()),
                macro_f1=math.fsum(f1)/len(LABELS), class_f1=dict(zip(LABELS, f1.tolist())),
                forehand_backhand_errors=int(cm[0,1]+cm[1,0]), confusion=cm.tolist())


@torch.no_grad()
def evaluate(model, part):
    model.eval()
    probs = model(torch.from_numpy(part["x"])).softmax(dim=1).cpu().numpy()
    cuts = np.cumsum(part["windows"])[:-1]
    avg = np.stack([window.mean(axis=0) for window in np.split(probs, cuts)])
    pred = avg.argmax(axis=1)
    rows = []
    for i, name in enumerate(part["files"]):
        rows.append(dict(file=name, true=LABELS[part["y"][i]], pred=LABELS[pred[i]],
                         score=float(avg[i, pred[i]]), windows=part["windows"][i]))
    return metrics(part["y"], pred), rows


def save_matrix(folder, stats):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    mat = np.asarray(stats["confusion"])
    figure = Figure(figsize=(5.5, 4.5), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    labels = [label.title() for label in LABELS]
    top = max(1, mat.max())
    ax.imshow(mat, vmin=0, vmax=top, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), labels)
    ax.set_yticks(range(len(LABELS)), labels)
    ax.set(xlabel="Prediction", ylabel="Ground truth",
           title=f"{folder.parent.name} ({folder.name}, n={mat.sum()})")
    for (i, j), n in np.ndenumerate(mat):
        ax.text(j, i, str(n), va="center", ha="center", fontsize=19,
                color="white" if n/top > .56 else "#082855")
    figure.savefig(folder/"confusion_matrix.png", dpi=200)
    figure.clear()


def report(folder, stats, rows):
    save_json(folder/"metrics.json", stats)
    save_csv(folder/"predictions.csv", rows)
    save_csv(folder/"confusion.csv", [dict(actual=label, **dict(zip(LABELS, row)))
                                      for label, row in zip(LABELS, stats["confusion"])])
    save_matrix(folder, stats)
    print(f'정답 {stats["correct"]}/{stats["total"]} | 정확도 {stats["accuracy"]:.1%} | '
          f'Macro-F1 {stats["macro_f1"]:.4f} | 포핸드 ↔ 백핸드 혼동 {stats["forehand_backhand_errors"]}건')
    print("혼동 행렬 (행=정답, 열=예측)  forehand / backhand / serve")
    for label, row in zip(LABELS, stats["confusion"]):
        print(f"{label:10}", *row)
    print("저장 위치", folder)


def train(mode, data, records):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    part = data["train"]
    shape = list(part["x"].shape[1:])
    model = make_model(mode, shape)
    tensors = TensorDataset(torch.from_numpy(part["x"]), torch.from_numpy(part["y_windows"]))
    loader = DataLoader(tensors, batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    folder = OUT/mode/"val"
    ckpt = ROOT/"checkpoints"/(mode+".pth")
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    history, best = [], -1
    for epoch in range(1, EPOCHS+1):
        model.train()
        loss_sum = 0
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach())*len(y)
        stats, rows = evaluate(model, data["val"])
        history.append(dict(epoch=epoch, train_loss=loss_sum/len(tensors),
                            val_macro_f1=stats["macro_f1"], val_accuracy=stats["accuracy"]))
        if stats["macro_f1"] > best:
            best = stats["macro_f1"]
            best_rows, best_stats = rows, stats
            settings = dict(mode=mode, shape=shape, labels=list(LABELS), best_epoch=epoch,
                            parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                            train_windows=len(tensors), val_windows=len(data["val"]["x"]),
                            seed=SEED, learning_rate=LEARNING_RATE, batch_size=BATCH_SIZE,
                            epochs=EPOCHS, train_val_files=records, torch_version=str(torch.__version__))
            torch.save(dict(state=model.state_dict(), settings=settings), ckpt)
    save_csv(folder/"history.csv", history)
    save_json(folder/"settings.json", settings)
    print(f'검증 기준으로 선택된 에포크 {settings["best_epoch"]}/{EPOCHS}')
    report(folder, best_stats, best_rows)
    return best_stats, settings
