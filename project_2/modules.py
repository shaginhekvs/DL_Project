import torch
from torch import empty
import math
# torch.set_grad_enabled(False)


def create_tensor_obj(pytensor, require_grad=True):
    """

    Parameters
    ----------
    pytensor :
        param require_grad:  (Default value = True)
    require_grad :
        (Default value = True)

    Returns
    -------

    
    """
    ret = Tensor(None, require_grad=require_grad)
    ret.data = pytensor.clone()
    return ret


class Module(object):
    """Base class to create a module.
    All modules inherit from this class and should
    implement forward() method.

    Parameters
    ----------

    Returns
    -------

    
    """

    def __init__(self, require_grad=True):
        self.input = None
        self.require_grad = require_grad

    def forward(self, *input, copy_input=True):
        """

        Parameters
        ----------
        *input :
            
        copy_input :
            (Default value = True)

        Returns
        -------

        
        """
        raise NotImplementedError

    def backward(self, *gradwrtoutput):
        """

        Parameters
        ----------
        *gradwrtoutput :
            

        Returns
        -------

        """
        # print('AT {}'.format(self.__class__))
        """

        Parameters
        ----------
        *gradwrtoutput :


        Returns
        -------

        """
        if not self.require_grad:
            raise RuntimeError(
                'Gradient computation is disabled for this module')
        if self.input is None:
            raise RuntimeError(
                'Forward was not called before the backward operation')

    def parameters(self):
        """ """
        return []

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def assign_grad(self, input_tensor, gradwrtoutput, aux_tensor, fn_grad):
        """

        Parameters
        ----------
        input_tensor :
            Input data
        gradwrtoutput :
            Gradient with respect to output
        aux_tensor :
            Other tensor that might be needed for differentiation
        fn_grad :
            Grad function

        Returns
        -------

        
        """
        def get_data(tensor_obj):
            """

            Parameters
            ----------
            tensor_obj :
                Returns the data of the tensor object.

            Returns
            -------

            
            """
            return tensor_obj.data if tensor_obj is not None else None
        if input_tensor.require_grad:
            tmp_grad = fn_grad(get_data(
                input_tensor), get_data(gradwrtoutput), get_data(aux_tensor))
            if input_tensor.grad is None:
                input_tensor.grad = tmp_grad
            else:
                input_tensor.grad += tmp_grad
            return tmp_grad
        else:
            return None

    def eval(self):
        """Switch to evaluation mode (useful for disabling dropout)"""
        pass

    def train(self):
        """Switch to training mode (useful for enabling dropout)"""
        pass

    def reset(self):
        """ """
        self.input = None


class Tensor(object):
    """Base class to define a tensor with autograd functionality built in.

    Parameters
    ----------
    size :
        Dimensiopn of the tensor object
    dtype :
        Default = None:
        Type of data contained in tensor floats, ints, etc
    require_grad :
        Default = False:
        Flag to enable/disable autograd functionality of tensor.
    grad_fn :
        Default = None:
        Flag to select the function that should be used to compute the gradient.

    Returns
    -------

    
    """

    def __init__(self, size, dtype=None, require_grad=False, grad_fn=None):
        self.size = size
        if size is not None:
            self.data = empty(size, dtype=dtype)

        self.require_grad = require_grad
        self.grad = None
        self.grad_fn = grad_fn
        self.dtype = dtype

    def zero_grad(self):
        """Clears the gradient, i.e, sets the gradient to 0.0"""
        if self.grad is not None:
            self.grad.zero_()

    def clone(self, keep_grad_fn=True):
        """Copy tensor data into new tensor

        Parameters
        ----------
        keep_grad_fn :
             (Default value = True)

        Returns
        -------

        """
        new_object = Tensor(
            None, require_grad=self.require_grad,
            grad_fn=self.grad_fn if keep_grad_fn else None)
        # if self.grad is not None:
        #     new_object.grad = self.grad.clone()
        new_object.data = self.data.clone()
        return new_object

    def reset(self):
        """ """
        if self.size is not None:
            self.data = empty(self.size, dtype=self.dtype)
        self.grad = None


class Init():
    """Class to containing various methods to initialize data.
    Only one method implemented here.

    Parameters
    ----------

    Returns
    -------

    
    """
    @staticmethod
    def xavier(in_features, out_features, tensor):
        """

        Parameters
        ----------
        in_features :
            param out_features:
        tensor :
            param out_features:
        out_features :
            

        Returns
        -------

        
        """
        # In place
        return tensor.normal_(0, math.sqrt(2 / (in_features + out_features)))


class Parameter(Tensor):
    """Base class to implement a tensor to hold parameters of modules

    Parameters
    ----------
    size :
        Size of parameters tensor
    dtype :
        Default = None:
        Data type float, int, etc
    require_grad :
        Default = True:
        Flag to enable/disable autograd
    init_function :
        Default = Init.xavier:
        Initialization function to use when creating the paramerter tensors.
    grad_fn :
        Default = None:
        Function to calculate gradient.
    name :
        Default = None:
        Set the name of parameter set.

    Returns
    -------

    
    """

    def __init__(self, size, dtype=None, require_grad=True,
                 init_function=Init.xavier, grad_fn=None,
                 name=None):
        super().__init__(size, dtype=dtype, require_grad=require_grad,
                         grad_fn=grad_fn)
        self.name = name

        if init_function is None:
            self.data.zero_()

        elif len(size) == 2:
            init_function(size[1], size[0], self.data)
        else:
            init_function(size[0], size[0], self.data)

    def reset(self, init_function=Init.xavier):
        """

        Parameters
        ----------
        init_function :
             (Default value = Init.xavier)

        Returns
        -------

        """

        super().reset()
        if init_function is None:
            self.data.zero_()
        elif len(self.data.shape) == 2:
            init_function(self.data.shape[1], self.data.shape[0], self.data)
        else:
            init_function(self.data.shape[0], self.data.shape[0], self.data)


class Sequential(Module):
    """Base class to build a neural network from all the modules sequentially.

    Parameters
    ----------
    eter :
        modules:
        The modules to be added to the network.

    Returns
    -------

    
    """

    def __init__(self, modules):
        super().__init__()
        self.modules = modules
        self.parameters_list = None

    def parameters(self):
        """Compile global list of all the parameters in the network"""
        if self.parameters_list is None:
            self.parameters_list = []
            for module in self.modules:
                self.parameters_list.extend(module.parameters())
        return self.parameters_list

    def forward(self, input_tensor, copy_input=True):
        """Compute the forward pass for each module of the network with
        input_tensor as initial input data.

        Parameters
        ----------
        input_tensor :
            Input data
        copy_input :
            Default = True:
            If false nn wil modify the original input data.

        Returns
        -------

        
        """
        if copy_input:
            self.input = input_tensor.clone(keep_grad_fn=False)
        else:
            self.input = input_tensor
        out_tensor = input_tensor
        for module in self.modules:
            out_tensor = module.forward(out_tensor, copy_input=copy_input)
        return out_tensor

    def backward(self, *gradwrtoutput):
        """Compute the backward pass in the network.

        Parameters
        ----------
        gradwrtoutput :
            Gradient with respect to output
        *gradwrtoutput :
            

        Returns
        -------

        
        """
        super().backward()

        if not len(self.modules):
            raise RuntimeError('Empty Sequential module')
        else:
            self.modules[-1].backward(*gradwrtoutput)

    def add_module(self, module):
        """Add a module to the neural network.

        Parameters
        ----------
        module :
            The module to be added.

        Returns
        -------

        
        """
        self.modules.append(module)
        if self.parameters_list is None:
            self.parameters_list = list(module.parameters())
        else:
            self.parameters_list.extend(module.parameters())

    def add_modules(self, modules):
        """Add multiple modules to the network

        Parameters
        ----------
        modules :
            

        Returns
        -------

        
        """
        for module in modules:
            self.add_module(module)

    def train(self):
        """Switch all modules to training mode."""
        for module in self.modules:
            module.train()

    def eval(self):
        """Switch all modules to testing mode"""
        for module in self.modules:
            module.eval()

    def reset(self):
        """ """
        super().reset()
        self.parameters_list = None
        for module in self.modules:
            module.reset()

    def __repr__(self):
        str_ret = 'Sequential model containing:'
        for module in modules:
            str_ret += '\n\t{}'.format(module)
        return str_ret
