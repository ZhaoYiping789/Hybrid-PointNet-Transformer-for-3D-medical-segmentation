import torch
import numpy as np
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, jaccard_score
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import label_binarize
from Dataloader import get_dataloaders
from Hybrid_PointNetTransformer import HybridPointNetTransformer
from PointNet2ssg import PointNet2SSG
import time

os.environ['CUDA_LAUNCH_BLOCKING'] = "1"
# Assuming the CTPointCloudDataset and get_dataloaders are defined as above
# Also assuming PointNet2SSG is defined as per your initial code

class Trainer:

    def __init__(self, model, train_loader, val_loader, test_loader, num_classes=2, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.num_classes = num_classes

        # Calculate class weights based on training data
        self.criterion = nn.NLLLoss(weight=self.get_class_weights(train_loader)).to(self.device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=0.001, weight_decay=1e-4)
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=20, gamma=0.7)

    def get_class_weights(self, loader):


        """
        Compute class weights based on the frequency in the training dataset.
        """
        counts = torch.zeros(self.num_classes)
        for batch in loader:
            labels = batch['labels'].view(-1)
            for i in range(self.num_classes):
                counts[i] += (labels == i).sum()
        counts = counts + 1e-6  # Prevent division by zero
        weights = 1.0 / counts
        weights = weights / weights.sum() * self.num_classes  # Normalize
        return weights.to(self.device)
    def dice_score(y_true, y_pred, epsilon=1e-6):
        """
        Compute the Dice Score between two binary arrays.

        Parameters:
            y_true (np.array): Ground truth binary labels.
            y_pred (np.array): Predicted binary labels.
            epsilon (float): Small constant to avoid division by zero.

        Returns:
            float: Dice Score.
        """
        intersection = np.logical_and(y_true, y_pred).sum()
        union = y_true.sum() + y_pred.sum()
        dice = (2.0 * intersection + epsilon) / (union + epsilon)
        return dice



    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        for batch in self.train_loader:
            points = batch['points'].to(self.device)  # [B, N, 3]
            labels = batch['labels'].to(self.device)  # [B, N]
            # print(points.shape)
            # print(labels.shape)
            if torch.min(labels) < 0 or torch.max(labels) >= self.num_classes:
              print(f"Labels out of range. Min: {torch.min(labels)}, Max: {torch.max(labels)}")
            self.optimizer.zero_grad()
            preds = self.model(points)  # [B, num_classes, N]
            preds = preds.permute(0, 2, 1).contiguous()  # [B, N, num_classes]
            preds = preds.view(-1, self.num_classes)  # [B*N, num_classes]
            labels = labels.view(-1)  # [B*N]

            loss = self.criterion(preds, labels)
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(self.train_loader)
        return avg_loss

    def evaluate(self, loader):
      self.model.eval()
      total_loss = 0.0
      all_preds = []
      all_labels = []
      with torch.no_grad():
        for batch in loader:
            points = batch['points'].to(self.device)  # [B, N, 3]
            labels = batch['labels'].to(self.device)  # [B, N]
            # print(labels.shape)
            preds = self.model(points)  # [B, num_classes, N]
            preds = preds.permute(0, 2, 1).contiguous()  # [B, N, num_classes]
            preds_softmax = torch.softmax(preds, dim=-1)  # [B, N, num_classes]
            preds_classes = torch.argmax(preds_softmax, dim=-1)  # [B, N]

            preds = preds.view(-1, self.num_classes)  # [B*N, num_classes]
            labels = labels.view(-1)
            # print("preds" + str(preds.shape))
            # print("labels" + str(labels.shape))  # [B*N]

            loss = self.criterion(preds, labels)
            total_loss += loss.item()
            # print(preds_classes.shape)

            # Flatten preds_classes before appending
            all_preds.append(preds_classes.cpu().numpy().reshape(-1))

            all_labels.append(labels.cpu().numpy())
            # print(labels.shape)

      avg_loss = total_loss / len(loader)
      all_preds = np.concatenate(all_preds, axis=0)
      all_labels = np.concatenate(all_labels, axis=0)
      # print(all_preds.shape)  # Should be (3072,)
      # print(all_labels.shape) # Should be (3072,)
      unique_preds = np.unique(all_preds)
      unique_labels = np.unique(all_labels)
      print(unique_preds)
      print(unique_labels)


      accuracy = accuracy_score(all_labels, all_preds)
      f1 = f1_score(all_labels, all_preds, average='weighted')
      precision = precision_score(all_labels, all_preds, average = "weighted")
      recall = recall_score(all_labels, all_preds, average = "weighted")
      mIou = jaccard_score(all_labels, all_preds, average = "weighted" )
      dice_score = Trainer.dice_score(all_labels, all_preds)


      return avg_loss, accuracy, f1, precision, recall, mIou, dice_score




    def train(self, num_epochs=100, save_path='best_model.pt'):
      train_losses = []
      val_losses = []
      val_accuracies = []
      val_f1s = []
      val_precisions = []
      val_recalls = []
      val_ious = []
      dice_scores = []

      best_val_iou = -1

      for epoch in range(num_epochs):
        train_loss = self.train_epoch()
        val_loss, val_acc, val_f1, val_precision, val_recall, val_iou, dice_score = self.evaluate(self.val_loader)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        val_f1s.append(val_f1)
        val_precisions.append(val_precision)
        val_recalls.append(val_recall)
        val_ious.append(val_iou)
        dice_scores.append(dice_score)

        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'  Train Loss: {train_loss:.4f}')
        print(f'  Val Loss: {val_loss:.4f}')
        print(f'  Val Accuracy: {val_acc:.4f}')
        print(f'  Val F1 Score: {val_f1:.4f}')
        print(f'  Val Precision: {val_precision:.4f}')
        print(f'  Val Recall: {val_recall:.4f}')
        print(f'  Val mIoU(jaccard score) Score: {val_iou:.4f}')
        print(f'  dice score: {dice_score:.4f}')


        # Save the best model based on F1 score
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            best_model_state = self.model.state_dict()
            torch.save(best_model_state, save_path)
            print(f'  Saving best model with Iou: {best_val_iou:.4f}')

        self.scheduler.step()

      print("Training complete! Best model saved.")

    # Plot training and validation metrics
      plt.figure(figsize=(15,5))
      plt.subplot(1, 3, 1)
      plt.plot(train_losses, label='Train Loss')
      plt.plot(val_losses, label='Val Loss')
      plt.xlabel('Epoch')
      plt.ylabel('Loss')
      plt.legend()
      plt.title('Loss Curves')

      plt.subplot(1, 3, 2)
      plt.plot(val_accuracies, label='Val Accuracy')
      plt.plot(val_f1s, label='Val F1 Score')
      plt.xlabel('Epoch')
      plt.ylabel('Metric')
      plt.legend()
      plt.title('Accuracy and F1 Score')

      plt.subplot(1, 3, 3)
      plt.plot(val_precisions, label='Val Precision')
      plt.plot(val_recalls, label='Val Recall')
      plt.plot(val_ious, label='Val mIoU')
      plt.plot(dice_scores, label = 'Dice_Score')
      plt.xlabel('Epoch')
      plt.ylabel('Metric')
      plt.legend()
      plt.title('Precision, Recall, mIoU, Dice Score')

      plt.tight_layout()
      plt.show()


    def test(self, loader, best_model_path='best_model.pt'):
      """
    Test the model on the test set using the best saved model.

    Parameters:
        loader (DataLoader): Test DataLoader.
        best_model_path (str): Path to the best saved model.
      """
    # Load the best model
      print(f"Loading best model from {best_model_path}...")
      self.model.load_state_dict(torch.load(best_model_path))
      self.model.eval()
      print("Model loaded successfully!")

      total_loss = 0.0
      all_preds = []
      all_labels = []

      with torch.no_grad():
        for batch in loader:
            points = batch['points'].to(self.device)  # [B, N, 3]
            labels = batch['labels'].to(self.device)  # [B, N]

            preds = self.model(points)  # [B, num_classes, N]
            preds = preds.permute(0, 2, 1).contiguous()  # [B, N, num_classes]
            preds_softmax = torch.softmax(preds, dim=-1)  # [B, N, num_classes]
            preds_classes = torch.argmax(preds_softmax, dim=-1)  # [B, N]

            preds = preds.view(-1, self.num_classes)  # [B*N, num_classes]
            labels = labels.view(-1)  # [B*N]

            loss = self.criterion(preds, labels)
            total_loss += loss.item()

            all_preds.append(preds_classes.cpu().numpy().reshape(-1))
            all_labels.append(labels.cpu().numpy())

      avg_loss = total_loss / len(loader)
      all_preds = np.concatenate(all_preds, axis=0)
      all_labels = np.concatenate(all_labels, axis=0)

    # Metrics computation
      accuracy = accuracy_score(all_labels, all_preds)
      f1 = f1_score(all_labels, all_preds, average='weighted')
      recall = recall_score(all_labels, all_preds, average='weighted')
      precision = precision_score(all_labels, all_preds, average='weighted', zero_division = 0)
      iou = jaccard_score(all_preds, all_labels, average = "weighted")
      dice_score = Trainer.dice_score(all_preds, all_labels)


      print("Test Metrics:")
      print(f'  Test Loss: {avg_loss:.4f}')
      print(f'  Test Accuracy: {accuracy:.4f}')
      print(f'  Test Precision: {precision:.4f}')
      print(f'  Test Recall: {recall:.4f}')
      print(f'  Test F1 Score: {f1:.4f}')
      print(f'  Test mIoU(jaccard score) Score: {iou:.4f}')
      print(f'  Dice Score: :{dice_score:.4f}')

def measure_inference_time(model, input_tensor):
    model.eval()  # Set model to evaluation mode
    with torch.no_grad():
        start_time = time.time()
        model(input_tensor)  # Forward pass
        end_time = time.time()
    inference_time = end_time - start_time
    print(f"Inference time: {inference_time:.4f} seconds")
    return inference_time

# Example Usage
if __name__ == '__main__':
    # Initialize DataLoaders
    data_root = "your data root"
    train_loader, val_loader, test_loader = get_dataloaders(data_root, batch_size=8, num_workers=4)
    bestt_model_path = "your dir/best_model_PointNetTransformer.pt"
    # Initialize model
    num_classes = 2  # Background and Targeted points
    model = HybridPointNetTransformer(num_classes=num_classes)
    # model = PointNet2SSG(num_classes = num_classes)
    # Initialize trainer
    trainer = Trainer(model, train_loader, val_loader, test_loader, num_classes=num_classes, device='cuda')

    # Start training
    num_epochs = 200
    trainer.train(num_epochs=num_epochs,save_path = bestt_model_path)

    # Test the model
    trainer.test(loader = test_loader, best_model_path = bestt_model_path)
    example_input = torch.randn(1, 2048, 3).to("cpu")  # Adjust input size as per model
    inference_time = measure_inference_time(model, example_input)