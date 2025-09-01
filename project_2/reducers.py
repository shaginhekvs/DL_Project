from modules import Module
from torch import empty


class Reducer(Module):
    """Base class for all reducer functions"""

    def __init__(self,require_grad=True):
        super().__init__(require_grad=require_grad)

    def forward(self, prediction_tensor, copy_input=True, *args, **kwargs):
        """Applies a forward pass through the network

        Parameters
        ----------
        prediction_tensor :
            Predicted values
        target_tensor :
            Target values
        copy_input :
            Default value = True)
        *args :
            
        **kwargs :
            

        Returns
        -------

        
        """
        raise NotImplementedError

    def backward(self):
        """Backpropagate the gradient through all differentiable layers"""
        super().backward()




class Sum(Reducer):
    """Sums up the outputs from different functions.
    The addition block in a network diagram.

    Parameters
    ----------

    Returns
    -------

    
    """

    def __init(self):
        super().__init__()

    def forward(self, prediction_tensor, copy_input=True):
        """

        Parameters
        ----------
        prediction_tensor :
            Tensor with data to be summed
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
        output_tensor = prediction_tensor.clone(keep_grad_fn=False)
        output_tensor.data = (output_tensor.data).sum()

        if output_tensor.require_grad and self.require_grad:
            output_tensor.grad_fn = self.backward

        return output_tensor

    def backward(self):
        """Compute backward pass"""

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
            grad = empty(input_tensor.shape).zero_().add_(1)
            return grad

        grad_input = self.assign_grad(self.input, None, None, gradient)
        if self.input.grad_fn is not None:
            self.input.grad_fn(grad_input)
