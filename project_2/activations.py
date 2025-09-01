from modules import Module, create_tensor_obj
from torch import empty, diag


class Activation(Module):
    """Base class for different activation layers"""

    def __init__(self, in_dim, require_grad=True):
        super().__init__(require_grad=require_grad)
        self.in_dim = in_dim


class ReLU(Activation):
    """Implements the Rectified Linear Unit activation layer

    Parameters
    ----------
    in_dim :
        Input dimension
    require_grad :
        Default = True:
        Flag to Enable/Disable differentiation

    Returns
    -------

    
    """

    def __init__(self, in_dim, require_grad=True):
        super().__init__(in_dim, require_grad=require_grad)

    def forward(self, input_tensor, copy_input=True):
        """Implements the forward pass for ReLU

        Parameters
        ----------
        input_tensor :
            Input data in tensorial form.
        copy_input :
            Default = True:
            If false activaitor will modify the original input data.

        Returns
        -------

        
        """
        if self.require_grad:
            if copy_input:
                self.input = input_tensor.clone()
            else:
                self.input = input_tensor
        output_tensor = input_tensor.clone(keep_grad_fn=False)
        output_tensor.data = output_tensor.data.max(
            empty(output_tensor.data.shape).zero_())
        if output_tensor.require_grad and self.require_grad:
            output_tensor.grad_fn = self.backward

        return output_tensor

    def backward(self, gradwrtoutput):
        """

        Parameters
        ----------
        gradwrtoutput :
            Gradient with respect to output

        Returns
        -------

        
        """
        super().backward(gradwrtoutput)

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
            grad = gradwrtoutput.clone()
            grad[input_tensor < 0] = 0
            return grad
        grad_input = self.assign_grad(
            self.input, gradwrtoutput, None, gradient)

        # Call

        if self.input.grad_fn is not None:

            self.input.grad_fn(grad_input)

    def __repr__(self):
        return 'Relu({})'.format(self.in_dim)


class TanH(Activation):
    """Implements the TanH activaiton layer

    Parameters
    ----------
    in_dim :
        Input dimension
    require_grad :
        Default = True:
        Flag to Enable/Disable autograd

    Returns
    -------

    
    """

    def __init__(self, in_dim, require_grad=True):
        super().__init__(in_dim, require_grad=require_grad)

    def tanh(self, input_tensor):
        """Tanh(input_tensor) elemnt wise.

        Parameters
        ----------
        input_tensor :
            Input data

        Returns
        -------

        
        """
        e_x = (input_tensor).exp()
        e_m_x = (-input_tensor).exp()
        return (e_x - e_m_x) / (e_x + e_m_x)

    def forward(self, input_tensor, copy_input=True):
        """Implements the forward pass for TanH

        Parameters
        ----------
        input_tensor :
            Input data in tensorial form.
        copy_input :
            Default = True:
            If false activaitor will modify the original input data.

        Returns
        -------

        
        """
        if self.require_grad:
            if copy_input:
                self.input = input_tensor.clone()
            else:
                self.input = input_tensor
        output_tensor = input_tensor.clone(keep_grad_fn=False)
        output_tensor.data = self.tanh(output_tensor.data)
        if output_tensor.require_grad and self.require_grad:
            output_tensor.grad_fn = self.backward

        return output_tensor

    def backward(self, gradwrtoutput):
        """

        Parameters
        ----------
        gradwrtoutput :
            Gradient with respect to output

        Returns
        -------

        
        """
        super().backward(gradwrtoutput)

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
            grad = self.tanh(input_tensor)
            grad = (1 - grad**2) * gradwrtoutput
            return grad

        grad_input = self.assign_grad(
            self.input, gradwrtoutput, None, gradient)

        if self.input.grad_fn is not None:
            self.input.grad_fn(grad_input)


class SoftMax(Activation):
    """Implements the SoftMax activaiton layer
    Softmax applied on Axis 1

    Parameters
    ----------
    in_dim :
        Input dimension
    require_grad :
        Default = True:
        Flag to Enable/Disable autograd

    Returns
    -------

    
    """

    def __init__(self, in_dim, require_grad=True):
        super().__init__(in_dim, require_grad=require_grad)
        self.output = None

    @staticmethod
    def softmax(input_tensor, axis=1):
        """Returns softmax(input_tensor) element wise.

        Parameters
        ----------
        input_tensor :
            Input data
        axis :
            Default value = 1)

        Returns
        -------

        
        """

        # Max is removed from tensor for numerical stability
        temp = (input_tensor - input_tensor.max(axis)
                [0].unsqueeze(axis)).exp()
        temp /= temp.sum(axis).unsqueeze(axis)
        return temp

    def forward(self, input_tensor, copy_input=True):
        """Implements the forward pass for SoftMAX

        Parameters
        ----------
        input_tensor :
            Input data in tensorial form.
        copy_input :
            Default = True:
            If false activaitor will modify the original input data.

        Returns
        -------

        
        """
        if self.require_grad:
            if copy_input:
                self.input = input_tensor.clone()
            else:
                self.input = input_tensor
        output_tensor = input_tensor.clone(keep_grad_fn=False)
        output_tensor.data = self.softmax(output_tensor.data)
        if output_tensor.require_grad and self.require_grad:
            output_tensor.grad_fn = self.backward

        self.output = output_tensor

        return output_tensor

    def backward(self, gradwrtoutput):
        """

        Parameters
        ----------
        gradwrtoutput :
            Gradient with respect to output

        Returns
        -------

        
        """

        def jacobian(x):
            """Softmax jacobian

            Parameters
            ----------
            x :
                

            Returns
            -------

            
            """
            return diag(x) - x.view(-1, 1).mm(x.view(1, -1))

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

            temp = empty(aux_tensor.shape).zero_()

            for i in range(temp.shape[0]):
                temp[i, :] = gradwrtoutput[i, :].view(
                    1, -1).mm(jacobian(aux_tensor[i, :]))
            return temp

        grad_input = self.assign_grad(
            self.input, gradwrtoutput, self.output, gradient)

        if self.input.grad_fn is not None:
            self.input.grad_fn(grad_input)

    def reset(self):
        """ """
        super().reset()
        self.output = None

    def __repr__(self):
        return 'Softmax({})'.format(self.in_dim)


class Sigmoid(Activation):
    """Implements the Sigmoid layer

    Parameters
    ----------
    in_dim :
        Input dimension
    require_grad :
        Default = True:
        Flag to Enable/Disable autograd

    Returns
    -------

    
    """

    def __init__(self, in_dim, require_grad=True):
        super().__init__(in_dim, require_grad=require_grad)

    def sigmoid(self, input_tensor):
        """

        Parameters
        ----------
        gradwrtoutput :
            Gradient with respect to output
        input_tensor :
            

        Returns
        -------

        
        """
        return 1 / (1 + (-1 * input_tensor).exp())

    def forward(self, input_tensor, copy_input=True):
        """Implements the forward pass for Sigmoid layer

        Parameters
        ----------
        input_tensor :
            Input data in tensorial form.
        copy_input :
            Default = True:
            If false activaitor will modify the original input data.

        Returns
        -------

        
        """
        if copy_input:
            self.input = input_tensor.clone()
        else:
            self.input = input_tensor
        output_tensor = input_tensor.clone(keep_grad_fn=False)
        output_tensor.data = self.sigmoid(output_tensor.data)
        if output_tensor.require_grad:
            output_tensor.grad_fn = self.backward

        return output_tensor

    def backward(self, gradwrtoutput):
        """

        Parameters
        ----------
        gradwrtoutput :
            Gradient with respect to output

        Returns
        -------

        
        """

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

            grad = self.sigmoid(input_tensor)
            grad = grad * (1 - grad)
            grad = grad * gradwrtoutput
            return grad

        grad_input = self.assign_grad(
            self.input, gradwrtoutput, None, gradient)

        if self.input.grad_fn is not None:
            self.input.grad_fn(grad_input)


class Dropout(Activation):
    """Implements the dropout layer
    drop_prob is the probability with which a neuron is dropped
    ideaaly should be applied just after a non-linear layer

    Parameters
    ----------
    in_dim :
        Input dimension
    require_grad :
        Default = True:
        Flag to Enable/Disable autograd

    Returns
    -------

    
    """

    def __init__(self, in_dim, drop_prob):
        super(Dropout, self). __init__(in_dim)
        self.drop_prob = drop_prob
        self.mask = None
        self.is_training = True

    def forward(self, input_tensor, copy_input=True):
        """Implements the forward pass for Dropout

        Parameters
        ----------
        input_tensor :
            Input data in tensorial form.
        copy_input :
            Default = True:
            If false activaitor will modify the original input data.

        Returns
        -------

        
        """
        if copy_input:
            self.input = input_tensor.clone()
        else:
            self.input = input_tensor
        output_tensor = input_tensor.clone(keep_grad_fn=False)
        self.mask = None

        if not self.is_training:
            return output_tensor

        tmp = (1 - self.drop_prob) + \
            empty(input_tensor.data.shape).zero_()

        self.mask = create_tensor_obj((1 / (1 - self.drop_prob + 1e-10)) *
                                      tmp.bernoulli())
        output_tensor.data = input_tensor.data * self.mask.data
        if output_tensor.require_grad:
            output_tensor.grad_fn = self.backward
        return output_tensor

    def backward(self, gradwrtoutput):
        """

        Parameters
        ----------
        gradwrtoutput :
            Gradient with respect to output

        Returns
        -------

        
        """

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
            if aux_tensor is None:
                return gradwrtoutput
            else:
                return aux_tensor * gradwrtoutput

        if self.is_training:
            mask = self.mask
        else:
            mask = None
        grad_input = self.assign_grad(
            self.input, gradwrtoutput, mask, gradient)

        if self.input.grad_fn is not None:
            self.input.grad_fn(grad_input)

    def train(self):
        """ """
        self.is_training = True

    def eval(self):
        """ """
        self.is_training = False

    def reset(self):
        """ """
        super().reset()
        self.mask = None
