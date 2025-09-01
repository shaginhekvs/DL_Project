from modules import Module
from torch import empty
from activations import SoftMax


class Loss(Module):
    """Base class for all loss functions.All losses should inherit from this class
    and implement forward pass, reduce and grad_reduce methods.

    Parameters
    ----------

    Returns
    -------

    
    """

    def __init__(self, reduction='mean', require_grad=True):
        """

        :param reduction: (Default value: 'mean')
            determines how the loss function should be aggregated.
            Only mean and sum aggregation are Implemented

        """
        super().__init__(require_grad=require_grad)
        self.reduction = reduction
        self.target = None
        self.reduction_size = None

    def forward(self, prediction_tensor, target_tensor, copy_input=True, *args, **kwargs):
        """Applies a forward pass through the network

        Parameters
        ----------
        prediction_tensor :
            Predicted values
        target_tensor :
            Target values
        copy_input :
            Default value = True)
            If true, clones the input tensors. Otherwise this function only copies their reference.
        *args :
            
        **kwargs :
            

        Returns
        -------

        
        """
        raise NotImplementedError

    def reset(self):
        """ """
        super().reset()
        self.target = None
        self.reduction_size = None

    def backward(self):
        """Backpropagate the gradient through all differentiable layers"""
        super().backward()
        if (self.target is None):
            raise RuntimeError(
                'Forward was not called before the backward operation or require_grad is false')

    def reduce(self, tensor):
        """

        Parameters
        ----------
        tensor :
            Tensor to reduce.

        Returns
        -------

        
        """
        self.reduction_size = tensor.numel()
        if self.reduction == 'mean':
            return tensor.mean()
        elif self.reduction == 'sum':
            return tensor.sum()
        else:
            raise RuntimeError('Reduction mode not implemented')

    def grad_reduce(self, tensor):
        """Scales the tensor for accumulating.

        Parameters
        ----------
        tensor :
            Tensor to reduce.

        Returns
        -------

        
        """
        if self.reduction_size is None:
            raise RuntimeError('No reduction during the forward pass')
        if self.reduction == 'mean':
            return tensor / self.reduction_size
        elif self.reduction == 'sum':
            return tensor.clone()
        else:
            raise RuntimeError('Reduction mode not implemented')


class MSE(Loss):
    """Compute Mean squared error loss"""

    def __init__(self, reduction='mean', require_grad=True):
        super().__init__(reduction=reduction, require_grad=require_grad)

    def forward(self, prediction_tensor, target_tensor, copy_input=True):
        """Comptute the loss function and stores the needed parameters for the backward pass

        Parameters
        ----------
        prediction_tensor :
            Prediciton tensor
        target_tensor :
            Target tensor
        copy_input :
            default: True)
            If true, clones the input tensors. Otherwise this function only copies their reference.

        Returns
        -------

        
        """
        error_msg = 'Prediction and target tensors do not have the same shape: {} and {} '.format(list(prediction_tensor.data.shape),
                                                                                                  list(target_tensor.data.shape))
        if len(prediction_tensor.data.shape) != len(target_tensor.data.shape):
            raise RuntimeError(error_msg)
        for idx, shp in enumerate(prediction_tensor.data.shape):
            if shp != target_tensor.data.shape[idx]:
                raise RuntimeError(error_msg)
        if self.require_grad:
            if copy_input:
                self.input = prediction_tensor.clone()
            else:
                self.input = prediction_tensor
            self.target = target_tensor.clone()
        output_tensor = prediction_tensor.clone(keep_grad_fn=False)

        output_tensor.data = self.reduce(
            (target_tensor.data.float() - output_tensor.data)**2)
        if output_tensor.require_grad and self.require_grad:
            output_tensor.grad_fn = self.backward

        return output_tensor

    def backward(self):
        """Compute the loss gradient and propagate it through the computation graph"""
        super().backward()

        def gradient(input_tensor, gradwrtoutput, aux_tensor):
            """

            Parameters
            ----------
            aux_tensor :
                param gradwrtoutput:
            input_tensor :
                
            gradwrtoutput :
                

            Returns
            -------

            
            """
            grad = self.grad_reduce(2 * (input_tensor - aux_tensor))
            return grad

        grad_input = self.assign_grad(self.input, None, self.target, gradient)

        if self.input.grad_fn is not None:
            self.input.grad_fn(grad_input)

    def reset(self):
        """ """
        super().reset()
        self.input = None
        self.target = None


class CrossEntropy(Loss):
    """Compute cross entropy loss"""

    def __init__(self, reduction='mean', require_grad=True):
        """

        :param reduction: (Default value: 'mean')
            determines how the loss function should be aggregated. Only mean and sum aggregation are
            Implemented

        """

        super().__init__(reduction=reduction, require_grad=require_grad)

    def forward(self, prediction_tensor, target_tensor, copy_input=True):
        """

        Parameters
        ----------
        prediction_tensor :
            Prediciton tensor
        target_tensor :
            Target tensor. Needs to be of long type
        copy_input :
            Default value = True)
            If true, clones the input tensors.
            Otherwise this function only copies their reference.

        Returns
        -------

        
        """
        if self.require_grad:
            if copy_input:
                self.input = prediction_tensor.clone()
            else:
                self.input = prediction_tensor
            self.target = target_tensor.clone()
        output_tensor = prediction_tensor.clone(keep_grad_fn=False)
        m = self.target.data.shape[0]
        tmp = -output_tensor.data[range(m), self.target.data.numpy()]
        tmp += (output_tensor.data.exp().sum(1)).log()

        output_tensor.data = self.reduce(tmp)
        if output_tensor.require_grad and self.require_grad:
            output_tensor.grad_fn = self.backward

        return output_tensor

    def backward(self):
        """ """
        super().backward()

        def gradient(input_tensor, gradwrtoutput, aux_tensor):
            """

            Parameters
            ----------
            input_tensor :
                Tensor to differentiate wrt
            gradwrtoutput :
                Gradient with respect to output
            aux_tensor :
                Other tensor that might be needed for differentiation

            Returns
            -------

            
            """
            m = aux_tensor.shape[0]
            grad = SoftMax.softmax(input_tensor)
            grad[range(m), aux_tensor.numpy()] -= 1
            grad = self.grad_reduce(grad)
            return grad

        grad_input = self.assign_grad(self.input, None, self.target, gradient)

        if self.input.grad_fn is not None:
            self.input.grad_fn(grad_input)
    


class BCELoss(Loss):
    """Binary cross Entropy loss"""

    def __init__(self, reduction='mean', require_grad=True):
        super().__init__(reduction=reduction, require_grad=require_grad)

    def forward(self, prediction_tensor, target_tensor, copy_input=True):
        """Computes and returns  the loss value

        Parameters
        ----------
        prediction_tensor :
            Prediction tensor
        target_tensor :
            Target tensor
        copy_input :
            Default value = True)

        Returns
        -------

        
        """
        if self.require_grad:
            if copy_input:
                self.input = prediction_tensor.clone()
            else:
                self.input = prediction_tensor
            self.target = target_tensor.clone()

        output_tensor = prediction_tensor.clone(keep_grad_fn=False)
        tmp = output_tensor.data
        target_tmp = target_tensor.data
        tmp = (target_tmp * tmp.log()) + \
            ((1 - target_tmp) * (1 - tmp).log())
        tmp *= -1

        output_tensor.data = self.reduce(tmp)
        if output_tensor.require_grad and self.require_grad:
            output_tensor.grad_fn = self.backward

        return output_tensor

    def backward(self):
        """ """
        super().backward()

        def gradient(input_tensor, gradwrtoutput, aux_tensor):
            """

            Parameters
            ----------
            input_tensor :
                Tensor to differentiate wrt
            gradwrtoutput :
                Gradient with respect to output
            aux_tensor :
                Other tensor that might be needed for differentiation

            Returns
            -------

            
            """
            grad = self.grad_reduce(
                (input_tensor - aux_tensor) / (input_tensor * (1 - input_tensor)))

            return grad

        grad_input = self.assign_grad(self.input, None, self.target, gradient)

        if self.input.grad_fn is not None:
            self.input.grad_fn(grad_input)
