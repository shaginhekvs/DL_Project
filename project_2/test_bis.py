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


class RObject():
    """Resettable object, this class is wrapping optimizers,schedulers and models so
        that we can reset their states when needed

    Parameters
    ----------
    obj_class : Class
        Class of the encapsulated object
    obj_args :
        encapsulated object args
    obj_kwargs :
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
              optimizer, loss, metric, log=False, train=True, torch_model=False):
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
    torch_model :
        (Default value = False)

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
            optimizer.zero_grad()
            if torch_model:
                loss_value.backward()

            else:
                loss.backward()
            optimizer.step()
    return acc_loss.value(), metric.value()


def train(X_train, y_train, X_test, y_test, nn, optimizer,
          loss, metric, batch_size=10, num_epochs=100, log=False, torch_model=False):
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
    torch_model :
        (Default value = False)

    Returns
    -------

    
    """
    if torch_model:
        nn = nn()
        optimizer = optimizer()
        loss = loss()

    train_loss_list, train_accuracy_list = [], []
    test_loss_list, test_accuracy_list = [], []
    timing_list = []
    x_train_batch = torch.split(X_train, batch_size)
    y_train_batch = torch.split(y_train, batch_size)
    x_test_batch = torch.split(X_test, batch_size)
    y_test_batch = torch.split(y_test, batch_size)

    if not torch_model:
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
                                               loss, metric, torch_model=torch_model)
        metric.reset()
        test_loss, test_accuracy = run_epoch(
            x_test_batch, y_test_batch, nn, optimizer, loss, metric, train=False, torch_model=torch_model)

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


def run(model, loss, nb_runs=1, save_path=None, log_full=False, log_min=False, epochs=100, batch_size=10,
        output_prep=None, categorical_target=False, torch_model=False):
    """Run training

    Parameters
    ----------
    model :
        
    loss :
        
    nb_runs :
        (Default value = 1)
    save_path :
        (Default value = None)
    log_full :
        (Default value = False)
    log_min :
        (Default value = False)
    epochs :
        (Default value = 100)
    batch_size :
        (Default value = 10)
    output_prep :
        (Default value = None)
    categorical_target :
        (Default value = False)
    torch_model :
        (Default value = False)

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
        print("Run With batch size {} and {}".format(batch_size, loss))
        print("-----------------------")

    if torch_model:
        optimizer = RObject(torch.optim.SGD, model(
        ).parameters(), lr=0.001, momentum=0.001)
    else:
        optimizer = optimizers.SGD(model.parameters(), lr=0.001, momentum=0.001)

    metric = metrics.Accuracy()
    for run_nb in range(nb_runs):
        if log_full or log_min:
            print('Run {}:'.format(run_nb))

        # Generate and standardize data
        X_train, Y_train = data_gen(1000)
        mean, std = X_train.mean(0), X_train.std(0)

        X_train.sub_(mean).div_(std)

        X_test, Y_test = data_gen(1000)
        X_test.sub_(mean).div_(std)

        Y_train = Y_train.long()
        Y_test = Y_test.long()
        if not categorical_target:
            Y_train = one_hot(Y_train).float()
            Y_test = one_hot(Y_test).float()
        # Train and validate
        result = train(
            X_train, Y_train, X_test, Y_test, model, optimizer, loss, metric,
            num_epochs=epochs, batch_size=n_batch, log=log_full, torch_model=torch_model)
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
        if torch_model:
            optimizer.reset(model().parameters())
        else:
            optimizer.reset(model.parameters())
        loss.reset()

    if save_path is not None:
        with open(save_path, 'wb') as f:
            pickle.dump(obj_to_save, f)


def create_net(with_softmax=True):
    """

    Parameters
    ----------
    with_softmax :
        (Default value = True)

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


def init_weights(m):
    """

    Parameters
    ----------
    m :
        

    Returns
    -------

    
    """
    if type(m) == torch.nn.Linear:
        modules.Init.xavier(m.in_features, m.out_features, m.weight.data)
        m.bias.data.zero_()


class Block(torch.nn.Module):
    """ """

    def __init__(self, with_softmax=True):

        super(Block, self).__init__()
        in_dim = 2
        out_dim = 25
        modules = []
        for j in range(3):
            modules.extend([torch.nn.Linear(in_dim, out_dim),
                            torch.nn.ReLU()])
            in_dim = out_dim

        modules.extend([torch.nn.Linear(out_dim, 2)])
        if with_softmax:
            modules.append(torch.nn.Softmax(dim=1))

        self.block = torch.nn.Sequential(*modules)
        self.block.apply(init_weights)

    def forward(self, x):
        """

        Parameters
        ----------
        x :
            

        Returns
        -------

        
        """
        return self.block(x)


if __name__ == '__main__':
    torch_model = True

    if not torch_model:
        torch.set_grad_enabled(False)


    for i in [8, 32, 64]:

        if torch_model:
            model = RObject(Block)
            loss_mse = RObject(torch.nn.MSELoss)
            print(model())

        else:
            model = create_net()
            loss_mse = losses.MSE()



        run(model, loss_mse, nb_runs=5, save_path='MSE_loss_b_{}{}.pkl'.format(
            i, '_T' if torch_model else ''), batch_size=i, log_min=True, torch_model=torch_model, log_full=False)

        if not torch_model:
            loss_ce = losses.CrossEntropy()
            model = create_net(with_softmax=False)
        else:
            loss_ce = RObject(torch.nn.CrossEntropyLoss)
            model = RObject(Block, with_softmax=False)
        run(model, loss_ce, nb_runs=5, save_path='CE_loss_b_{}{}.pkl'.format(
            i, '_T' if torch_model else ''), batch_size=i, log_min=True, categorical_target=True, torch_model=torch_model,
            log_full=False)
