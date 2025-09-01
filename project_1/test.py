import torch
from dlc_practical_prologue import generate_pair_sets
from torch.utils.data import DataLoader
from contextlib import ExitStack
import torch.nn as nn
from model import *
from dataset import *
import numpy as np
from itertools import product
import time
import argparse

# Defines program args
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=25,
                    help='Nb epochs')
parser.add_argument('--mlf', type=int, default=1,
                    help='Scaling factor for main loss')
parser.add_argument('--alf', type=int, default=2,
                    help='Scaling factor for auxiliary loss')
parser.add_argument('--lr', type=float, default=0.1,
                    help='Learning rate')
parser.add_argument('--no_batch_norm', action='store_true',
                    default=False, help='if we batch norm is enabled')
parser.add_argument('--feat_vec_size', type=int,
                    default=128, help='Feature vector size')
parser.add_argument('--p_dropout', type=int,
                    default=0.5, help='Dropout probability')
parser.add_argument('--nb_evals', type=int,
                    default=1, help='Number of times to evaluate')
parser.add_argument('--reduced_log', action='store_true',
                    default=False, help='Log only final results of every model')
args_input = parser.parse_args()


class RObject():
    """
    Resettable object, this class is wrapping optimizers,schedulers and models so
        that we can reset their states when needed

    Parameters
    ----------
    obj_class: Class
        Class of the encapsulated object
    obj_args: 
        encapsulated object args
    obj_kwargs:
        encapsulated object named arguments


    Returns
    -------

    
    """

    def __init__(self, obj_class, *obj_args, **obj_kwargs):
        self.obj_instance = obj_class(*obj_args, **obj_kwargs)
        self.obj_args = list(obj_args)
        self.obj_kwargs = obj_kwargs
        self.obj_class = obj_class

    def __call__(self):
        return self.obj_instance

    def reset(self, *args, **kwargs):
        """

        Parameters
        ----------
        *args :
            arguments to update
            
        **kwargs :
            Keyed arguments to update

        Returns
        -------

        
        """
        if len(args):
            for i in range(len(args)):
                if args[i] is not None:
                    self.obj_args[i] = args[i]
        self.obj_kwargs.update(kwargs)

        self.obj_instance = self.obj_class(*self.obj_args, **self.obj_kwargs)


def accuracy(output, target):
    """Computes the accuracy score

    Parameters
    ----------
    output :
        Prediction
    target :
        Ground truth
        

    Returns
    -------

    
    """
    return (output == target.float()).sum().item()


def epoch(dataloader, net, optimizer, criterion, train=True, criterion_ratio=1,
          aux_criterion=None, aux_ratio=0, log=False):
    """Training/test epoch wrapper

    Parameters
    ----------
    dataloader :
        dataloader from which the data is sampled
    net :
        network to train
    optimizer :
        Optimizer to use
    criterion :
        Main loss function (BCE loss)
    train :
        Default value = True)
        Indicates if this is a training or test epoch
    criterion_ratio :
        Default value = 1)
        Multiplicative factor for the main loss
    aux_criterion :
        Default value = None)
        Auxiliary loss function (cross entropy)
    aux_ratio :
        Default value = 0)
        Multiplicative factor for the auxiliary loss
    log :
        Default value = False)
        if True, log the final accuracies and loss on the epoch

    Returns
    -------

    
    """
    acc_accumulator_1 = 0
    acc_accumulator_2 = 0
    loss_accumuator = 0
    nb_loops = 0

    # Disable batch norm paramters update and dropout if we are not training
    if train:
        if log:
            print('\tTrain:')
        net.train()
    else:
        if log:
            print('\tTest:')
        net.eval()

    # Disable gradient if this is a test epoch
    with torch.no_grad() if not train else ExitStack() as gs:

        for batch in dataloader:
            loss = 0
            # clear gradients
            if train:
                optimizer.zero_grad()

            nb_loops += batch['input'].shape[0]

            # Predictions
            out = net(batch['input'])
            results, digit_1, digit_2 = out

            results = results.squeeze(1)

            # Computes the loss
            if criterion is not None:
                loss = criterion_ratio * \
                    criterion(results, batch['label'].float())

            if (aux_criterion is not None) and aux_ratio != 0:
                loss += aux_ratio * \
                    (aux_criterion(
                        digit_1, batch['classes'][:, 0]) +
                     aux_criterion(digit_2, batch['classes'][:, 1]))

            # Compute the accuracies
            tmp_acc_1 = (results > 0.5).float()
            tmp_acc_2 = (digit_1.argmax(1) <= digit_2.argmax(1)).float()

            acc_accumulator_1 += accuracy(tmp_acc_1, batch['label'])
            acc_accumulator_2 += accuracy(tmp_acc_2, batch['label'])
            loss_accumuator += (loss.item() * batch['input'].shape[0])

            # Update the model parameters if this is a training epoch
            if train:
                loss.backward()
                optimizer.step()
            del results
            del loss
    # Compute the mean scores
    acc_accumulator_1 /= (nb_loops)
    acc_accumulator_2 /= (nb_loops)
    loss = loss_accumuator / nb_loops
    # Print the epoch scores
    if log:
        print('\t\tAccuracy classifier: {} |\t Accuracy digits: {} |\t LOSS: {}'.format(acc_accumulator_1,
                                                                                    acc_accumulator_2, loss))
    return acc_accumulator_1, acc_accumulator_2, loss


def compute_mean_and_std(array):
    """Computes the mean and std of the array passed in parameter

    Parameters
    ----------
    array :
        

    Returns
    -------

    
    """
    array = np.array(array)
    return array.mean(), array.std()


def print_score(score, text, percent=True):
    """Score printing function

    Parameters
    ----------
    score : List
        Mean and stard deviation to print

    text : String
        Score name
        
    percent : Boolean(Default value = True)
        If true. Display scores as percentage

    Returns
    -------

    
    """
    if percent:
        print('{text}_mean: {mean}% |\t {text}_std: {std}%'.format(mean=score[0] * 100, std=score[1] * 100,
                                                                   text=text))
    else:
        print('{text}_mean: {mean} |\t {text}_std: {std}'.format(mean=score[0], std=score[1],
                                                                 text=text))


def train_and_test(net_wrapper, optimizer_wrapper, class_loss=True,
                   digit_loss=True, epochs=25, nb_evals=10,
                   log=False, aux_ratio=1, criterion_ratio=1,log_full=False):
    """

    Parameters
    ----------
    net_wrapper :
        network wrapped in a resetter class
    optimizer_wrapper :
        Optimizer wrapped in a resetter class
    class_loss :
        (Default value = True)
        If true use the Main loss
    digit_loss :
        (Default value = True)
        If true use the auxiliary loss
    epochs :
        (Default value = 25)
        Number of training epochs
    nb_evals :
        (Default value = 10)
        Number of evaluation to average upon
    log :
        (Default value = False)
        If true, log the resuls
    aux_ratio :
        (Default value = 1)
        multplicative factor fo the auxiliary loss
    criterion_ratio :
        (Default value = 1)
        multplicative factor fo the main loss

    Returns
    -------

    
    """

    loss_cross_entropy = nn.CrossEntropyLoss() if digit_loss else None

    loss_BCE = nn.BCEWithLogitsLoss() if class_loss else None

    # Results accumulator
    results = {'accs_1_train': [],
               'accs_2_train': [],
               'accs_1_test': [],
               'accs_2_test': [],
               'loss_train': [],
               'loss_test': []}

    for _ in range(nb_evals):
        # reset network and optimizer
        net_wrapper.reset()
        optimizer_wrapper.reset(net_wrapper().parameters())
        net = net_wraper()
        optimizer = optimizer_wrapper()
        for i in range(epochs):
            # Training epoch
            if log_full:
                print('Epoch {}:'.format(i))
            acc_1, acc_2, loss = epoch(data_train, net, optimizer, loss_BCE,
                                       aux_criterion=loss_cross_entropy, aux_ratio=aux_ratio,
                                       criterion_ratio=criterion_ratio,log=log_full)
        results['accs_1_train'].append(acc_1)
        results['accs_2_train'].append(acc_2)
        results['loss_train'].append(loss)

        # Test epoch
        acc_1, acc_2, loss = epoch(data_test, net, optimizer, loss_BCE, train=False,
                                   aux_criterion=loss_cross_entropy, aux_ratio=aux_ratio,
                                   criterion_ratio=criterion_ratio,log=log_full)
        # Accumulate scores
        results['accs_1_test'].append(acc_1)
        results['accs_2_test'].append(acc_2)
        results['loss_test'].append(loss)
    for array in results.keys():
        # Compute means and stds
        results[array] = compute_mean_and_std(results[array])

    # Log results
    if log or log_full:
        print('Train:-------')
        print_score(results['accs_1_train'], 'Accuracy classifier')
        print_score(results['accs_2_train'], 'Accuracy digits')
        print_score(results['loss_train'], 'loss', percent=False)
        print('Test:-------')
        print_score(results['accs_1_test'], 'Accuracy classifier')
        print_score(results['accs_2_test'], 'Accuracy digits')
        print_score(results['loss_test'], 'loss', percent=False)
        print('------------------------------------------------')
    return results


# Generate data
train_img, train_target, train_class, test_img, test_target, test_class = generate_pair_sets(
    1000)
mu, std = train_img.mean(), train_img.std()
data_train = DataLoader(ImageDataset(train_img, train_target, train_class,
                                     mean=mu, std=std), shuffle=True, batch_size=128)
data_test = DataLoader(ImageDataset(test_img, test_target, test_class,
                                    mean=mu, std=std), shuffle=True, batch_size=256)


# Generate all the combinations that we want to try
running_param = {'weight_sharing': False,
                 'loss_digits': False,
                 'loss_class': False,
                 'model': CNN}
# perms = list(product([True, False], repeat=4))
perms = [(True, True, True, True),(False, True, True, True)]
keys = ['model', 'loss_class', 'loss_digits', 'weight_sharing']
optimizer_params = {'lr': args_input.lr}
net_params = {'batch_norm': not (args_input.no_batch_norm),
              'feat_vec_size': args_input.feat_vec_size,
              'p_dropout': args_input.p_dropout}
optimizer_class = torch.optim.SGD
aux_ratio = args_input.alf
criterion_ratio = args_input.mlf
print('Setup')
print(args_input)
print('------------------------')

log = True
timing = time.time()

# Run for multiple parameters combinations
for perm in perms:
    timing_model = time.time()
    if not(perm[1] or perm[2]):
        continue
    str_setting = ''
    for idx, key in enumerate(keys):

        if key == 'model':
            elem = 'A' if perm[idx] else 'B'
        else:
            elem = perm[idx] 
        str_setting += '{}: {} |'.format(key, elem)
    print(str_setting)
    weight_sharing = perm[3]
    net = CNN if perm[0] else CNN_2
    net_params['weight_sharing'] = weight_sharing
    net_wraper = RObject(net, **net_params)
    optimizer_wrapper = RObject(
        optimizer_class, net_wraper().parameters(), **optimizer_params)

    train_and_test(net_wraper, optimizer_wrapper,
                   class_loss=perm[1], digit_loss=perm[2], epochs=args_input.epochs,
                   nb_evals=args_input.nb_evals,
                   log=log, aux_ratio=aux_ratio, criterion_ratio=criterion_ratio,log_full=not args_input.reduced_log)
    print('Running time model: {}s'.format(time.time() - timing_model))

    print()
print('Running time: {}s'.format(time.time() - timing))
