
class EarlyStopper:
    """
    Implements early stopping based on validation loss.
    
    Args
    ----
    patience: int, optional
        Number of epochs to wait for improvement before stopping. Defaults to 3.
    min_delta: float, optional
        Minimum change in validation loss to be considered an improvement. Defaults to 0.
        
    Attributes
    ----------
    patience: int, optional
        Number of epochs to wait for improvement before stopping.
    min_delta: float, optional
        Minimum change in validation loss to be considered an improvement. 
    counter: int
        Counter to track consecutive epochs without improvement.
    min_validation_loss: float
        Minimum validation loss observed so far.
    
    Source
    ------
    https://stackoverflow.com/questions/71998978/early-stopping-in-pytorch
    """
    def __init__(self, patience=3, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_validation_loss = float('inf')

    def early_stop(self, validation_loss: float):
        """
        Checks if early stopping criteria are met based on the given validation loss.

        Args
        ----
        validation_loss: float
            Current validation loss.

        Returns
        -------
        bool
            True if early stopping condition is met, False otherwise.
        """
        if validation_loss < self.min_validation_loss:
            self.min_validation_loss = validation_loss
            self.counter = 0
        elif validation_loss > (self.min_validation_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True
        return False
    