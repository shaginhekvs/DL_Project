import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """
    Class representing a convolutional blocks

    Attributes
    ----------
    in_c:  
        Number of channel in input
    out_c:
        Number of channel in output
    kernel_size: 
        (default: 3)
        size of convolutional kernel
    padding: 
        (default: 1)
        Padding value
     batch_norm: 
        (default: True)
        Determines if batch normalization should be enabled for this block
    max_pool: 
        (default: True)
        If true, add a max pooling layer to the block


    """

    def __init__(self, in_c, out_c, kernel_size=3, padding=1, batch_norm=True, max_pool=True):

        super(Block, self).__init__()
        elems = [nn.Conv2d(in_c, out_c, kernel_size=kernel_size, padding=padding),
                 nn.ReLU(inplace=True)]

        if batch_norm:
            elems.append(nn.BatchNorm2d(out_c))
        if max_pool:
            elems.append(nn.MaxPool2d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*elems)

    def forward(self, x):
        """

        Parameters
        ----------
        x :
            input

        Returns
        -------


        """
        return self.block(x)


class FeatVector(nn.Module):
    """Feature vector extractor

        Parameters
        ----------
        batch_norm: (default: True)
                Determines if batch normalization+dropout should be enabled 
        max_pool: (default: True)
                If true, add a max pooling layer to the blocks
        feat_vec_size: (default: 128)
                Size of feature vector
        p_dropout (default:0.5)
                Dropout probability
        """

    def __init__(self, batch_norm=True, max_pool=True, feat_vec_size=128, p_dropout=0.5):

        super(FeatVector, self).__init__()
        self.all_conv_layers = nn.Sequential(Block(1, 32, batch_norm=batch_norm, max_pool=max_pool),
                                             Block(32, 64, batch_norm=batch_norm, max_pool=max_pool))
        if max_pool:
            in_fc = 64 * 3 * 3
        else:
            in_fc = 64 * 14 * 14
        elems = [nn.Linear(in_fc, feat_vec_size)]
        if batch_norm:
            elems.append(nn.Dropout(p_dropout))
        elems.append(nn.ReLU(True))
        self.fc = nn.Sequential(*elems)

    def forward(self, x):
        """

        Parameters
        ----------
        x :
            Input

        Returns
        -------


        """
        x = self.all_conv_layers(x)
        return self.fc(x.view(-1, x.shape[1] * x.shape[2] * x.shape[3]))


class CNN(nn.Module):
    """
    Model A

    Parameters
    -----------

    batch_norm: 
        (default: True)
    Determines if batch normalization+dropout should be enabled 
    max_pool: (default: True)
        If true, add a max pooling layer to the blocks
    feat_vec_size: (default: 128)
        Size of feature vector
    p_dropout (default:0.5)
        Dropout probability

    """

    def __init__(self, batch_norm=True, max_pool=True, weight_sharing=True,
                 feat_vec_size=256, p_dropout=0.5):
        """


        """
        super(CNN, self).__init__()
        self.weight_share = weight_sharing
        if not weight_sharing:
            self.featExtractor_1 = FeatVector(
                batch_norm=batch_norm, max_pool=max_pool, feat_vec_size=feat_vec_size, p_dropout=p_dropout)
            self.featExtractor_2 = FeatVector(
                batch_norm=batch_norm, max_pool=max_pool, feat_vec_size=feat_vec_size, p_dropout=p_dropout)
            self.fc_class_1 = nn.Linear(feat_vec_size, 10)
            self.fc_class_2 = nn.Linear(feat_vec_size, 10)
        else:
            self.featExtractor = FeatVector(
                batch_norm=batch_norm, max_pool=max_pool, feat_vec_size=feat_vec_size, p_dropout=p_dropout)
            self.fc_class = nn.Linear(feat_vec_size, 10)
        self.output = nn.Linear(feat_vec_size * 2, 1)

    def forward(self, x):
        """

        Parameters
        ----------
        x :


        Returns
        -------
        prediction


        """
        if self.weight_share:
            feat_1 = self.featExtractor(x[:, 0, :, :].unsqueeze(1))
            digit_1 = self.fc_class(feat_1)
            feat_2 = self.featExtractor(x[:, 1, :, :].unsqueeze(1))
            digit_2 = self.fc_class(feat_2)
        else:
            feat_1 = self.featExtractor_1(x[:, 0, :, :].unsqueeze(1))
            digit_1 = self.fc_class_1(feat_1)
            feat_2 = self.featExtractor_2(x[:, 1, :, :].unsqueeze(1))
            digit_2 = self.fc_class_2(feat_2)
        output = self.output(torch.cat((feat_1, feat_2), 1))
        return output, digit_1, digit_2


class CNN_2(nn.Module):
    """
    Model B

    Parameters
    -----------

    batch_norm: 
        (default: True)
    Determines if batch normalization+dropout should be enabled 
    max_pool: (default: True)
        If true, add a max pooling layer to the blocks
    feat_vec_size: (default: 128)
        Size of feature vector
    p_dropout (default:0.5)
        Dropout probability

    """

    def __init__(self, batch_norm=True, max_pool=True, weight_sharing=True, feat_vec_size=256, p_dropout=0.5):

        super(CNN_2, self).__init__()
        self.weight_share = weight_sharing
        if not weight_sharing:
            self.featExtractor_1 = FeatVector(
                batch_norm=batch_norm, max_pool=max_pool, feat_vec_size=feat_vec_size, p_dropout=p_dropout)
            self.featExtractor_2 = FeatVector(
                batch_norm=batch_norm, max_pool=max_pool, feat_vec_size=feat_vec_size, p_dropout=p_dropout)
            self.fc_class_1 = nn.Linear(feat_vec_size, 10)
            self.fc_class_2 = nn.Linear(feat_vec_size, 10)
        else:
            self.featExtractor = FeatVector(
                batch_norm=batch_norm, max_pool=max_pool, feat_vec_size=feat_vec_size, p_dropout=p_dropout)
            self.fc_class = nn.Linear(feat_vec_size, 10)
        self.output = nn.Linear(20, 1)

    def forward(self, x):
        """

        Parameters
        ----------
        x :


        Returns
        -------


        """
        if self.weight_share:
            feat_1 = self.featExtractor(x[:, 0, :, :].unsqueeze(1))
            digit_1 = self.fc_class(feat_1)
            feat_2 = self.featExtractor(x[:, 1, :, :].unsqueeze(1))
            digit_2 = self.fc_class(feat_2)
        else:
            feat_1 = self.featExtractor_1(x[:, 0, :, :].unsqueeze(1))
            digit_1 = self.fc_class_1(feat_1)
            feat_2 = self.featExtractor_2(x[:, 1, :, :].unsqueeze(1))
            digit_2 = self.fc_class_2(feat_2)
        cat_o = F.relu(torch.cat((digit_1, digit_2), 1))
        output = self.output(cat_o)
        return output, digit_1, digit_2
