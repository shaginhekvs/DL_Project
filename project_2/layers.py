from modules import Parameter, Module


class Layer(Module):
    """The base class for making a neural net layer."""

    def __init__(self, in_dim, out_dim, require_grad=True):
        super().__init__(require_grad=require_grad)
        self.in_dim = in_dim
        self.out_dim = out_dim


class Linear(Layer):
    """The Linear class applies a linear transform to input data.

    Parameters
    ----------
    in_dim :
        Size of input
    out_dim :
        Size of output
    bias :
        Default = True:
        Switch to activate/deactivate additive bias
    required_grad :
        Default = True:
        Enable automatic gradient computation

    Returns
    -------

    
    """

    def __init__(self, in_dim, out_dim, bias=True, require_grad=True):
        super().__init__(in_dim, out_dim, require_grad=require_grad)

        self.weights = Parameter(
            [out_dim, in_dim], require_grad=require_grad, name='Lin_weight')
        if bias:
            self.bias = Parameter(
                [1, out_dim], require_grad=require_grad,
                name='bias', init_function=None)
        else:
            self.bias = None

    def parameters(self):
        """The parameters for the layer i.e weight and bias for each neuron."""
        if self.bias is None:
            return [self.weights]
        else:
            return [self.weights, self.bias]

    def forward(self, input_tensor, copy_input=True):
        """Implements the forward pass: w*X+b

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
        if self.require_grad:
            if copy_input:
                self.input = input_tensor.clone()
            else:
                self.input = input_tensor
        output_tensor = input_tensor.clone(keep_grad_fn=False)
        output_tensor.data = output_tensor.data.mm(self.weights.data.t())
        if self.bias is not None:
            output_tensor.data += self.bias.data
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
        if not self.require_grad:
            return

        def grad_fn_weight(input_tensor, gradwrtoutput, aux_tensor):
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
            gradwrtoutput = gradwrtoutput.t()
            return (gradwrtoutput).mm(aux_tensor)

        def grad_fn_bias(input_tensor, gradwrtoutput, aux_tensor):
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
            return gradwrtoutput.sum(0).view(1, -1)

        def grad_fn_input(input_tensor, gradwrtoutput, aux_tensor):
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
            return gradwrtoutput.mm(aux_tensor)

        self.assign_grad(self.weights,
                         gradwrtoutput, self.input, grad_fn_weight)

        self.assign_grad(self.bias,
                         gradwrtoutput, self.input, grad_fn_bias)

        grad_input = self.assign_grad(self.input,
                                      gradwrtoutput, self.weights, grad_fn_input)

        if self.input.grad_fn is not None:
            self.input.grad_fn(grad_input)

    def reset(self):
        """ """
        self.weights.reset()
        self.bias.reset()

    def __repr__(self):
        return "Linear({},{})".format(self.in_dim, self.out_dim)
