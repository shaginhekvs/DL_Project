from torch.utils.data import Dataset


class ImageDataset(Dataset):
    """Loads Labeled images from disk

        Parameters
        -----------
        inputs: 
                 Input images
        targets: 
                 ordering labels
        classes: 
                 digits classes
        mean:
            (default: None)
            If defined, mean used to standardize data
        std:
            (default: None)
            if defined, std used to standardize data

         """

    def __init__(self, inputs, targets,
                 classes, mean=None, std=None):

        if mean is not None:
            self.inputs = inputs - mean
        if std is not None:
            self.inputs /= std
        self.targets = targets
        self.classes = classes

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        sample = {'input': self.inputs[idx],
                  'label': self.targets[idx],
                  'classes': self.classes[idx]}
        return sample
