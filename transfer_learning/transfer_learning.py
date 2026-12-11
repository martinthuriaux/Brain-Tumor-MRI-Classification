import csv
import re
import time
from pathlib import Path

from torchvision import models
import torch.nn as nn
import torch
from transfer_learning.transfer_learning_preprocessing import get_transfer_loaders
from sklearn.metrics import (accuracy_score, recall_score, f1_score, 
                             precision_score, confusion_matrix, 
                             classification_report
                             )




CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "checkpoints"
EPOCHS = 30
SNAPSHOT_EVERY = 5   # also save the weights every 5 epochs (transfer<N>_epoch5.pth, ..._epoch10.pth, ...)


def get_device():
    """Use an NVIDIA GPU or an Apple Silicon GPU if there is one, otherwise the CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def next_run_number(folder):
    """Return the next free run number N, based on the transfer<N>_... files already in folder."""
    numbers = []
    for path in folder.glob("transfer*"):
        match = re.fullmatch(r"transfer(\d+)_(epoch\d+_best_model\.pth|history\.csv)", path.name)
        if match:
            numbers.append(int(match.group(1)))
    return max(numbers, default=0) + 1


def main():
    # each run writes its own transfer<N>_... files and never overwrites an earlier run
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    run_number = next_run_number(CHECKPOINT_DIR)

    # training history: one row per epoch, used by evaluationTransfer.py to plot the curves
    history_path = CHECKPOINT_DIR / f"transfer{run_number}_history.csv"

    # load pretrained ResNet18
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    # freeze pretrained parameter, so that the pre-trained parameters
    # are not updated during training, we use the ReseNet18 already trained parameters
    for param in model.parameters():
        param.requires_grad = False


    model.fc = nn.Linear(model.fc.in_features, 4) # new layer w. random weights/biases

    # move the model to the GPU if there is one (before the optimiser is created)
    device = get_device()
    print("Using device:", device)
    model = model.to(device)

    # 3 loaders that have been preprocessed for ResNet18
    train_loader, val_loader, test_loader, classes = get_transfer_loaders()

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.fc.parameters(),lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=2*EPOCHS)


    def validate (model, val_loader, criterion):

        model.eval()

        total_loss = 0.0
        all_predictions = []
        all_labels = []

        with torch.no_grad():

            for images, labels in val_loader:

                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)
                total_loss += loss.item() * images.size(0)
                predictions = outputs.argmax(dim=1)

                all_predictions.extend(predictions.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())

        avg_loss = total_loss / len(val_loader.dataset)
        accuracy = accuracy_score(all_labels, all_predictions)
        recall = recall_score(
            all_labels, all_predictions, 
            average="macro", zero_division=0
        )
        f1 = f1_score(
            all_labels, all_predictions,
            average="macro", zero_division=0
        )
    
        return avg_loss, accuracy, recall, f1
    

    

    num_epochs = EPOCHS

    with open(history_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_accuracy",
                                "val_loss", "val_accuracy", "epoch_seconds"])

    # best model so far: highest validation accuracy, ties broken by the lower validation loss
    # (same rule as cnn/train.py)
    best_accuracy = -1.0
    best_loss = float("inf")
    best_path = None

    for epoch in range(num_epochs):

        epoch_start = time.time()

        # training
        model.eval()
        model.fc.train()


        running_loss = 0.0
        correct = 0

        for images, labels in train_loader:

            images, labels = images.to(device), labels.to(device)

            # reset gradient from previous batch
            optimizer.zero_grad()

            # forward pass
            outputs = model(images)

            # calculate loss
            loss = criterion(outputs, labels)

            # backpropagation
            loss.backward()

            # update the classifier parameters
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(dim=1) == labels).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = correct / len(train_loader.dataset)

        val_loss, val_acc, val_recall, val_f1 = validate(model, val_loader, criterion)            

        scheduler.step()  # lower the learning rate for the next epoch

        # Display results for this epoch
        print(
                f"Epoch {epoch+1}/{num_epochs} | "
                f"Train loss: {train_loss:.4f} | "
                f"Val loss: {val_loss:.4f} | "
                f"Accuracy: {val_acc:.2%} | "
                f"Recall: {val_recall:.2%} | "
                f"F1: {val_f1:.2%}"
            )

        # add this epoch to the history (accuracies in %, like the CNN history)
        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch + 1, round(train_loss, 6), round(100 * train_acc, 4),
                                    round(val_loss, 6), round(100 * val_acc, 4),
                                    round(time.time() - epoch_start, 1)])

        # save the model only if this epoch is the best one so far
        if val_acc > best_accuracy or (val_acc == best_accuracy and val_loss < best_loss):
            best_accuracy = val_acc
            best_loss = val_loss

            new_path = CHECKPOINT_DIR / f"transfer{run_number}_epoch{epoch + 1}_best_model.pth"
            torch.save(model.state_dict(), new_path)

            # delete this run's previous best, so each run keeps exactly one file
            if best_path is not None:
                best_path.unlink(missing_ok=True)
            best_path = new_path

        # every SNAPSHOT_EVERY epochs, also save the weights as they are now, whether or not this
        # epoch is the best, so evaluationTransfer.py --epoch <E> can show how the model changes during training
        if (epoch + 1) % SNAPSHOT_EVERY == 0:
            snapshot_path = CHECKPOINT_DIR / f"transfer{run_number}_epoch{epoch + 1}.pth"
            torch.save(model.state_dict(), snapshot_path)
            print(f"  Snapshot saved to {snapshot_path.name}")

    print(f"Best model: {best_path.name} (Val accuracy = {best_accuracy:.2%})")


if __name__ == "__main__":
    main()
