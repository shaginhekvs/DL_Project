from torch import FloatTensor, LongTensor
import torch
import math
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
import losses
import modules
import optimizers
import activations
import layers
import metrics
import pickle
import time
torch.set_grad_enabled(False)
import argparse

# Defines program args
parser = argparse.ArgumentParser()
parser.add_argument('--epochs', type=int, default=50,
                    help='Nb epochs')
parser.add_argument('--nb_evals', type=int,
                    default=1, help='Number of times to evaluate')
parser.add_argument('--reduced_log', action='store_true',
                    default=False, help='Log only final results of every model')
parser.add_argument('--optimizer', choices=['sgd','aggmo'],
                    default='sgd', help='Optimizer to use')
parser.add_argument('--batch_size', type=int,
                    default=16, help='Batch size')
parser.add_argument('--save_results', action='store_true',
                    default=False, help='Save resulting scores in a pickle for further plotting')
args_input = parser.parse_args()

def data_gen(data_dim):
    """Generate random data uniformely between 0 and 1. each with a
    label 0 if outside the disk of radius 1/√2π and 1 inside

    Parameters
    ----------
    data_dim : number of points to generate


    Returns
    -------


    """
    X = FloatTensor(data_dim, 2).uniform_()
    Y = (X - FloatTensor([0.5, 0.5])).norm(p=2,
                                           dim=1) < 1 / math.sqrt(2 * math.pi)

    return X, Y


def one_hot(Y):
    """

    Parameters
    ----------
    Y :


    Returns
    -------


    """
    num_classes = int(max(Y).item() + 1)
    temp = Y.new(Y.shape[0], num_classes).zero_()
    temp[list(range(Y.shape[0])), Y.numpy()] = 1
    return temp


def run_epoch(batches, targets, nn,
              optimizer, loss, metric, log=False, train=True):
    """

    Parameters
    ----------
    batches :
        batches to train on
    nn :
        Network to optimize
    loss :
        loss function
    log :
        (Default value = False)
    train :
        (Default value = True)
    targets :
        Ground truths
    optimizer :

    metric :
        metric to test the model performance

    Returns
    -------


    """
    acc_loss = metrics.Accumulator()
    if train:
        nn.train()
    else:
        nn.eval()
    for idx, (batch, target) in enumerate(zip(batches, targets)):

        output = nn(batch)
        loss_value = loss(output, target)
        acc_loss.add(loss_value.data.item())
        metric_value = metric.add(output, target)

        if log:
            print('Loss is {} : {}'.format(idx, loss_value.data.item()))
            print('Accuracy is {} : {}'.format(idx, metric_value))
        if train:
            loss.backward()
            optimizer.step()
    return acc_loss.value(), metric.value()


def train(X_train, y_train, X_test, y_test, nn, optimizer,
          loss, metric, batch_size=10, num_epochs=100, log=False):
    """

    Parameters
    ----------
    X_train :
        Training samples
    X_test :
        Test samples
    nn :
        Network to optimize
    loss :
        loss function to use
    batch_size :
        (Default value = 10)
    num_epochs :
        (Default value = 100)
    log :
        (Default value = False)
    y_train :
        Training ground truth
    y_test :
        Test ground truth
    optimizer :
        Optimizer to use
    metric :
        Metric to use

    Returns
    -------


    """

    train_loss_list, train_accuracy_list = [], []
    test_loss_list, test_accuracy_list = [], []
    timing_list = []
    x_train_batch = torch.split(X_train, batch_size)
    y_train_batch = torch.split(y_train, batch_size)
    x_test_batch = torch.split(X_test, batch_size)
    y_test_batch = torch.split(y_test, batch_size)

    x_train_batch = [modules.create_tensor_obj(
        reduced) for reduced in x_train_batch]
    y_train_batch = [modules.create_tensor_obj(
        reduced) for reduced in y_train_batch]

    x_test_batch = [modules.create_tensor_obj(
        reduced) for reduced in x_test_batch]

    y_test_batch = [modules.create_tensor_obj(
        reduced) for reduced in y_test_batch]

    train_loss, train_accuracy, test_loss, test_accuracy = 0.0, 0.0, 0.0, 0.0
    time_start = time.time()
    for epoch in range(num_epochs):
        train_loss, train_accuracy = run_epoch(x_train_batch, y_train_batch, nn, optimizer,
                                               loss, metric)
        metric.reset()
        test_loss, test_accuracy = run_epoch(
            x_test_batch, y_test_batch, nn, optimizer, loss, metric, train=False)

        metric.reset()

        train_loss_list.append(train_loss)
        train_accuracy_list.append(train_accuracy)
        test_loss_list.append(test_loss)
        test_accuracy_list.append(test_accuracy)
        timing_list.append(time.time() - time_start)
        if log:
            print('Training Set @ Epoch {}:'.format(epoch))
            print('Loss = {:.16f} Accuracy = {:.6f} '.format(
                train_loss, train_accuracy))
            print()
            print('Test Set @ Epoch {}:'.format(epoch))
            print('Loss = {:.16f} Accuracy = {:.6f} '.format(
                test_loss, test_accuracy))
            print('----------------------------------------------')
            print()
    result = {'train_loss_list': train_loss_list,
              'test_loss_list': test_loss_list,
              'train_accuracy_list': train_accuracy_list,
              'test_accuracy_list': test_accuracy_list,
              'timing_list': timing_list}
    return result


def run(train_data, test_data, model, loss, nb_runs=1, save_path=None, log_full=False, log_min=False, epochs=100, batch_size=10):
    """Run training

    Parameters
    ----------
    train_data :
        Training samples and targets

    test_data :
        Test samples and targets
    model :
        Network to train

    loss :
        loss function to use
    nb_runs :
        (Default value = 1)
        number of time to run the model
    save_path :
        (Default value = None)
        Indicate where to the runs scores (Accuracy,loss and timing)
    log_full :
        (Default value = False)
        Indicate if we should log epochs and runs scores
    log_min :
        (Default value = False)
        Indicate if we should log runs scores
    epochs :
        (Default value = 100)
    batch_size :
        (Default value = 10)



    Returns
    -------


    """

    # Object to store containing training performances

    if save_path is not None:
        obj_to_save = {'train_loss_list': [],
                       'test_loss_list': [],
                       'train_accuracy_list': [],
                       'test_accuracy_list': [],
                       'timing_list': []}
    n_batch = batch_size
    if log_min or log_full:
        print("Run With batch size {} and {}".format(
            batch_size, loss.__class__.__name__))
        print("-----------------------")

    if args_input.optimizer == 'sgd':
        optimizer = optimizers.SGD(model.parameters(), lr=0.01, momentum=0.01)
    else:
        optimizer = optimizers.SGD_aggMo(model.parameters(), lr=0.005)

    metric = metrics.Accuracy()
    X_train, Y_train = train_data
    X_test, Y_test = test_data
    for run_nb in range(nb_runs):
        if log_full or log_min:
            print('Run {}:'.format(run_nb))

        # Train and validate
        result = train(
            X_train, Y_train, X_test, Y_test, model, optimizer, loss, metric,
            num_epochs=epochs, batch_size=n_batch, log=log_full)
        if log_min or log_full:
            print("Training Set: [Loss:{:.2f}, Accuracy:{:.2f}%] ".format(
                result['train_loss_list'][-1], result['train_accuracy_list'][-1] * 100))
            print("Test Set:     [Loss:{:.2f}, Accuracy:{:.2f}%] ".format(
                result['test_loss_list'][-1], result['test_accuracy_list'][-1] * 100))
            print("-----------------------")

        # Store scores for later use
        if save_path is not None:
            for key in obj_to_save.keys():
                obj_to_save[key].append(result[key])

        # Reset training params
        model.reset()
        optimizer.reset(model.parameters())
        loss.reset()

    if save_path is not None:
        print('Saved scores!')
        with open(save_path, 'wb') as f:
            pickle.dump(obj_to_save, f)


def create_net(with_softmax=True):
    """Create network to be train

    Parameters
    ----------
    with_softmax :
        (Default value = True)
        If true add softmax to the last layer

    Returns
    -------


    """
    in_dim = 2
    out_dim = 25
    model = modules.Sequential([])

    for j in range(3):
        model.add_modules([layers.Linear(in_dim, out_dim),
                           activations.ReLU(out_dim)])
        in_dim = out_dim

    model.add_module(layers.Linear(out_dim, 2))
    if with_softmax:
        model.add_module(activations.SoftMax(2))

    return model


if __name__ == '__main__':
    print('Setup:')
    print(args_input)
    print('--------------------------')
    # Generate and standardize data
    X_train, Y_train = data_gen(1000)
    mean, std = X_train.mean(0), X_train.std(0)

    X_train.sub_(mean).div_(std)

    X_test, Y_test = data_gen(1000)
    X_test.sub_(mean).div_(std)

    Y_train_categorical = Y_train.long()
    Y_test_categorical = Y_test.long()
    Y_train_one_hot = one_hot(Y_train).float()
    Y_test_one_hot = one_hot(Y_test).float()

    # Run tests and save resulting scores in a file

    model = create_net()
    loss_mse = losses.MSE()




    run((X_train, Y_train_one_hot), (X_test, Y_test_one_hot), model,
        loss_mse, batch_size=args_input.batch_size, log_full=not args_input.reduced_log, nb_runs=args_input.nb_evals,
        log_min=True,epochs=args_input.epochs,save_path = 'MSE_data.pkl' if args_input.save_results else None)
    loss_ce = losses.CrossEntropy()
    model = create_net(with_softmax=False)

    run((X_train, Y_train_categorical), (X_test, Y_test_categorical), model, loss_ce, batch_size=args_input.batch_size,
        log_full=not args_input.reduced_log,log_min=True, nb_runs=args_input.nb_evals,
        epochs=args_input.epochs,save_path = 'CE_data.pkl' if args_input.save_results else None)

