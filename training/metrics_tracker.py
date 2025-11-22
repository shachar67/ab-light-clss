

class AverageMeter:
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MetricsTracker:
    def __init__(self):
        self.train_losses = []
        self.train_accs = []
        self.val_losses = []
        self.val_accs = []
        self.val_precisions = []
        self.val_recalls = []
        self.val_epochs = []
        
        self.best_val_acc = 0.0
        self.best_epoch = 0
    
    def update_train(self, loss, accuracy):
        self.train_losses.append(loss)
        self.train_accs.append(accuracy)
    
    def update_val(self, epoch, loss, accuracy, precision, recall):
        self.val_epochs.append(epoch)
        self.val_losses.append(loss)
        self.val_accs.append(accuracy)
        self.val_precisions.append(precision)
        self.val_recalls.append(recall)
        
        if accuracy > self.best_val_acc:
            self.best_val_acc = accuracy
            self.best_epoch = epoch
            return True
        return False
    
    def get_history(self):
        return {
            'train_losses': self.train_losses,
            'train_accs': self.train_accs,
            'val_losses': self.val_losses,
            'val_accs': self.val_accs,
            'val_precisions': self.val_precisions,
            'val_recalls': self.val_recalls,
            'val_epochs': self.val_epochs,
            'best_val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch,
        }

