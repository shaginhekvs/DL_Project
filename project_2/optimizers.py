from torch import empty
import torch


class Optimizer(object):
    """The Optimizer base class.
    All optimizers should inherit from this base class
    and should implement the step() method.

    Parameters
    ----------

    Returns
    -------

    
    """

    def __init__(self, params, lr=0.1, weight_decay=0):
        self.lr = lr
        self.weight_decay = weight_decay
        self.params = list(params)

    def step(self, zero_grad=True):
        """Computes one step of the optimizer

        Parameters
        ----------
        zero_grad :
             (Default value = True)

        Returns
        -------

        """
        raise NotImplementedError

    def reset(self, params):
        """

        Parameters
        ----------
        params :
            

        Returns
        -------

        """
        self.params = params

    def zero_grad(self):
        """ """
        for idx, param in enumerate(self.params):
            if param.grad is not None:
                param.zero_grad()


class SGD(Optimizer):
    """The SGD class supports stochastic gradient descent.

    Parameters
    ----------
    lr :
        Default value = 0.1:
        Learning rate
    momentum :
        Default value = 0:
        Specify momentum for SGD
    nesterov :
        Default False:
        Enables/Disables Nesterov momentum
    weight :
        decay: Default value = 0:
        L2 penalty
    dampening :
        Default value = 0:
        Dampening value for momentum

    Returns
    -------

    
    """

    def __init__(self, params, lr=0.1, momentum=0,
                 nesterov=False, weight_decay=0,
                 dampening=0):
        super().__init__(params, lr=lr, weight_decay=weight_decay)
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.dampening = dampening
        self.momentum_params = None

    def step(self, zero_grad=True):
        """

        Parameters
        ----------
        zero_grad :
            Default value = True:
            Set's the gradients to zero for the optimized tensors.

        Returns
        -------

        
        """
        for idx, param in enumerate(self.params):
            if param.grad is None:
                continue
            tmp_grad = param.grad.clone()

            if self.weight_decay != 0:
                tmp_grad.add_(self.weight_decay, param.data)

            if self.momentum != 0:
                if self.momentum_params is None:
                    # Init momentum
                    self.momentum_params = [
                        empty(x.data.shape).zero_() for x in self.params]

                    self.momentum_params[idx].mul_(
                        self.momentum).add_(tmp_grad)
                else:
                    self.momentum_params[idx].mul_(self.momentum).add_(
                        1 - self.dampening, tmp_grad)

                if self.nesterov:
                    tmp_grad = tmp_grad + self.momentum * \
                        self.momentum_params[idx]
                else:
                    tmp_grad = self.momentum_params[idx]
            param.data.add_(-self.lr, tmp_grad)
            if zero_grad:
                param.zero_grad()

    def reset(self, params):
        """

        Parameters
        ----------
        params :
            

        Returns
        -------

        """
        super().reset(params)
        self.momentum_params = None

    def __repr__(self):
        ret = "SGD: lr= {},momentum= {},weight_decay={},nesterov={},dampening={}"
        return ret.format(self.lr, self.momentum, self.weight_decay, self.nesterov, self.dampening)


class SGD_aggMo(Optimizer):
    """The SGD Momentum based optimizer from https://arxiv.org/pdf/1804.00325.pdf

    Parameters
    ----------
    lr :
        Default value = 0.1:
        Learning rate
    weight :
        decay: Default value = 0:
        L2 penalty
    dampening :
        Default value = [0,0.9,0.99]:
        Dampening value for momentum

    Returns
    -------

    
    """

    def __init__(self, params, lr=0.1, weight_decay=0,
                 dampening=[0, 0.9, 0.99]):
        super().__init__(params, lr=lr, weight_decay=weight_decay)
        self.lr = lr
        self.dampening = dampening
        self.momentum_params = None

    def step(self, zero_grad=True):
        """

        Parameters
        ----------
        zero_grad :
            Default value = True:
            Set's the gradients to zero for the optimized tensors.

        Returns
        -------

        
        """
        for idx, param in enumerate(self.params):
            if param.grad is None:
                continue
            tmp_grad = param.grad.clone()

            if self.weight_decay != 0:
                tmp_grad.add_(self.weight_decay, param.data)

            if self.momentum_params is None:
                # Init momentum
                self.momentum_params = []
                for damp in self.dampening:
                    self.momentum_params.append(
                        [empty(x.data.shape).zero_() for x in self.params])

            list_momentum_params = []
            cur_momentum_params = empty(param.data.shape).zero_()
            for i, damp in enumerate(self.dampening):
                self.momentum_params[i][idx] = torch.mul(
                    self.momentum_params[i][idx], damp) - tmp_grad
                cur_momentum_params.add_(1.0, self.momentum_params[i][idx])

            param.data.add_(self.lr / len(self.dampening), cur_momentum_params)
            if zero_grad:
                param.zero_grad()

    def reset(self, params):
        """

        Parameters
        ----------
        params :
            

        Returns
        -------

        """
        super().reset(params)
        self.momentum_params = None
