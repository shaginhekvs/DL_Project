import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

import modules
import activations
import layers
import reducers
import losses
import optimizers
torch.set_grad_enabled(False)
"""
File to test all modules. 
Compares outputs when using custom and pytorch functions. 
Prints OK if error between the outputs is < tolerance
TO BE USED WITH PYTEST
"""


def optimizer_test(optimizer, optimizer_pytorch,
                   optimizer_args, optimizer_kwargs,
                   atol=1e-5, rtol=1e-5):
    """Test the various optimizers available by building a neural net.
    Input is a randomly generated tensor.

    Parameters
    ----------
    optimizer :
        param optimizer_pytorch:
    optimizer_args :
        param optimizer_kwargs:
    atol :
        Default value = 1e-5)
    rtol :
        Default value = 1e-5)
    optimizer_pytorch :
        
    optimizer_kwargs :
        

    Returns
    -------

    
    """

    test_tensor = torch.randn(7, 5) * 10

    linear_layer = layers.Linear(5, 2)
    optimizer = optimizer(
        linear_layer.parameters(), *optimizer_args, **optimizer_kwargs)

    tensor_obj = modules.Tensor(None, require_grad=True)
    tensor_obj.data = test_tensor.clone()
    output = linear_layer(tensor_obj, copy_input=False)
    reducer = reducers.Sum()
    reducer(output, copy_input=False)
    reducer.backward()

    with torch.enable_grad():
        test_tensor_copy = test_tensor.clone()
        test_tensor_copy.requires_grad = True
        weight_copy = Parameter(linear_layer.weights.data.clone())
        bias_copy = Parameter(linear_layer.bias.data.clone())
        optimizer_pytorch = optimizer_pytorch(
            [weight_copy, bias_copy], *optimizer_args, **optimizer_kwargs)

        linear_response = F.linear(test_tensor_copy, weight_copy, bias_copy)

        sum_ = linear_response.sum()
        sum_.backward()

        assert torch.allclose(
            weight_copy.grad, linear_layer.weights.grad, atol=atol, rtol=rtol)

        assert torch.allclose(
            bias_copy.grad, linear_layer.bias.grad, atol=atol, rtol=rtol)

        optimizer_pytorch.step()

    print(weight_copy)
    print(linear_layer.weights.data)
    optimizer.step()

    assert torch.allclose(
        weight_copy, linear_layer.weights.data, atol=atol, rtol=rtol)

    assert torch.allclose(
        bias_copy, linear_layer.bias.data, atol=atol, rtol=rtol)


def activation_test(input_tensor, activation,
                    activation_pytorch, atol=1e-5, rtol=1e-5):
    """

    Parameters
    ----------
    input_tensor :
        param activation:
    activation_pytorch :
        param atol:  (Default value = 1e-5)
    rtol :
        Default value = 1e-5)
    activation :
        
    atol :
        (Default value = 1e-5)

    Returns
    -------

    
    """
    test_tensor = input_tensor
    tensor_obj = modules.Tensor(None, require_grad=True)
    tensor_obj.data = test_tensor.clone()

    activation_instance = activation(input_tensor.shape[1])
    reducer = reducers.Sum()
    activation_response = activation_instance(tensor_obj, copy_input=False)
    print(activation_response.data)

    reducer(activation_response, copy_input=False)

    reducer.backward()

    with torch.enable_grad():
        test_tensor_copy = test_tensor.clone()
        test_tensor_copy.requires_grad = True
        activation_response_torch = activation_pytorch(test_tensor_copy)
        sum_ = activation_response_torch.sum()
        grad_pytorch = torch.autograd.grad(sum_, test_tensor_copy)[0]

    print(activation_response_torch.data)
    assert torch.allclose(
        grad_pytorch.data, tensor_obj.grad, atol=atol, rtol=rtol)

    assert torch.allclose(
        activation_response_torch.data, activation_response.data,
        atol=atol, rtol=rtol)


def loss_test(input_tensor, target, loss,
              loss_pytorch, atol=1e-5, rtol=1e-5, reduction='mean'):
    """

    Parameters
    ----------
    input_tensor :
        param target:
    loss :
        param loss_pytorch:
    atol :
        Default value = 1e-5)
    rtol :
        Default value = 1e-5)
    reduction :
        Default value = 'mean')
    target :
        
    loss_pytorch :
        

    Returns
    -------

    
    """
    test_tensor = input_tensor
    tensor_obj = modules.Tensor(None, require_grad=True)
    tensor_obj.data = test_tensor.clone()

    target_tensor_obj = modules.Tensor(None, require_grad=True)
    target_tensor_obj.data = target.clone()

    loss_instance = loss(reduction=reduction)
    loss_response = loss_instance(
        tensor_obj, target_tensor_obj, copy_input=False)

    loss_instance.backward()

    with torch.enable_grad():
        test_tensor_copy = test_tensor.clone()
        test_tensor_copy.requires_grad = True

        loss_response_torch = loss_pytorch(
            test_tensor_copy, target, reduction='mean')
        grad_pytorch = torch.autograd.grad(
            loss_response_torch, test_tensor_copy)[0]

        print(grad_pytorch)
        print(tensor_obj.grad)
        print(loss_response_torch)
        print(loss_response.data)

        del target

    assert torch.allclose(
        grad_pytorch.data, tensor_obj.grad, atol=atol, rtol=rtol)

    assert torch.allclose(
        loss_response_torch.data, loss_response.data,
        atol=atol, rtol=rtol)


def test_relu():
    """ """
    test_tensor = (torch.zeros(5, 5) + 1)
    test_tensor[:2][:, :2] = -1
    activation_test(test_tensor, activations.ReLU, F.relu)


def test_tanh():
    """ """
    test_tensor = torch.randn(5, 5) * 10
    activation_test(test_tensor, activations.TanH, torch.tanh)


def test_sigmoid():
    """ """
    test_tensor = torch.randn(5, 5) * 10
    activation_test(test_tensor, activations.Sigmoid, torch.sigmoid)


def test_softmax():
    """ """
    test_tensor = torch.randn(5, 5) * 10
    activation_test(test_tensor, activations.SoftMax,
                    lambda x: F.softmax(x, dim=1))


def test_mse():
    """ """
    test_tensor = torch.zeros(5, 5) + 1
    target_tensor = torch.zeros(5, 5) + 4
    loss_test(test_tensor, target_tensor,
              losses.MSE, F.mse_loss)


def test_cross_entropy():
    """ """
    test_tensor = torch.rand(5, 5)
    target_tensor = torch.randint(0, 5, (5,))
    loss_test(test_tensor, target_tensor,
              losses.CrossEntropy, F.cross_entropy)


def test_BCEloss():
    """ """
    test_tensor = torch.rand(5,)
    target_tensor = torch.randint(0, 5, (5,)).float()
    loss_test(test_tensor, target_tensor,
              losses.BCELoss, F.binary_cross_entropy)


def test_linear():
    """ """
    atol = 1e-5
    rtol = 1e-5
    test_tensor = torch.randn(7, 5) * 10
    linear_layer = layers.Linear(5, 2)
    tensor_obj = modules.Tensor(None, require_grad=True)
    tensor_obj.data = test_tensor.clone()
    output = linear_layer(tensor_obj, copy_input=False)
    reducer = reducers.Sum()
    reducer(output, copy_input=False)
    reducer.backward()

    with torch.enable_grad():
        test_tensor_copy = test_tensor.clone()
        test_tensor_copy.requires_grad = True
        weight_copy = Parameter(linear_layer.weights.data.clone())
        bias_copy = Parameter(linear_layer.bias.data.clone())

        linear_response = F.linear(test_tensor_copy, weight_copy, bias_copy)
        sum_ = linear_response.sum()
        grad_pytorch = torch.autograd.grad(
            sum_, test_tensor_copy, retain_graph=True)[0]
        grad_pytorch_weight = torch.autograd.grad(
            sum_, weight_copy, retain_graph=True)[0]
        grad_pytorch_bias = torch.autograd.grad(sum_, bias_copy)[0]

    assert torch.allclose(
        output.data, linear_response, atol=atol, rtol=rtol)
    assert torch.allclose(
        tensor_obj.grad, grad_pytorch, atol=atol, rtol=rtol)
    assert torch.allclose(
        linear_layer.bias.grad, grad_pytorch_bias, atol=atol, rtol=rtol)
    assert torch.allclose(
        linear_layer.weights.grad, grad_pytorch_weight, atol=atol, rtol=rtol)


def test_sequential():
    """ """
    atol = 1e-5
    rtol = 1e-5
    test_tensor = torch.randn(7, 5)
    layers_d = [layers.Linear(5, 2), activations.ReLU(
        2), layers.Linear(2, 1),
        activations.Sigmoid(1)]
    sequential_model = modules.Sequential(layers_d)
    tensor_obj = modules.Tensor(None, require_grad=True)
    tensor_obj.data = test_tensor.clone()
    output = sequential_model(tensor_obj, copy_input=False)
    reducer = reducers.Sum()
    reducer(output, copy_input=False)
    reducer.backward()

    with torch.enable_grad():
        model_pytorch = []
        test_tensor_copy = test_tensor.clone()
        test_tensor_copy.requires_grad = True

        for elem in layers_d:
            if isinstance(elem, activations.ReLU):
                model_pytorch.append(torch.nn.ReLU())
            elif isinstance(elem, activations.Sigmoid):
                model_pytorch.append(torch.nn.Sigmoid())
            else:
                linear_layer = torch.nn.Linear(elem.in_dim, elem.out_dim)
                linear_layer.weight = Parameter(elem.weights.data.clone())
                linear_layer.bias = Parameter(elem.bias.data.clone())
                model_pytorch.append(linear_layer)

        model_pytorch = torch.nn.Sequential(*model_pytorch)
        response = model_pytorch(test_tensor_copy)
        sum_ = response.sum()
        grad_pytorch = torch.autograd.grad(
            sum_, test_tensor_copy, retain_graph=True)[0]

    assert torch.allclose(
        output.data, response, atol=atol, rtol=rtol)
    assert torch.allclose(
        tensor_obj.grad, grad_pytorch, atol=atol, rtol=rtol)


def test_stop_grad():
    """Test if weight freezing works well"""
    test_tensor = torch.randn(7, 5)
    layers_d = [layers.Linear(5, 2, require_grad=False), activations.ReLU(
        2, require_grad=False), layers.Linear(2, 1),
        activations.Sigmoid(1)]
    sequential_model = modules.Sequential(layers_d)
    layer_freezed_weights = layers_d[0].weights.data 
    layer_freezed_bias = layers_d[0].bias.data 
    tensor_obj = modules.Tensor(None, require_grad=True)
    tensor_obj.data = test_tensor.clone()
    output = sequential_model(tensor_obj, copy_input=False)
    reducer = reducers.Sum()
    reducer(output, copy_input=False)
    reducer.backward()
    print(layer_freezed_weights)

    assert (layer_freezed_weights == layers_d[0].weights.data).all()
    assert (layer_freezed_bias == layers_d[0].bias.data).all()


def test_complete():
    """ """
    atol = 1e-5
    rtol = 1e-5
    test_tensor = torch.randn(30, 5)
    target_tensor = torch.randn(30, 2)
    layers_d = [layers.Linear(5, 2), activations.ReLU(
        2), layers.Linear(2, 2),
        activations.SoftMax(2)]
    reducer = losses.MSE()
    sequential_model = modules.Sequential(layers_d)

    optimizer = optimizers.SGD(sequential_model.parameters(), momentum=0.1)
    with torch.enable_grad():
        model_pytorch = []

        for elem in layers_d:
            if isinstance(elem, activations.ReLU):
                model_pytorch.append(torch.nn.ReLU())
            elif isinstance(elem, activations.SoftMax):
                model_pytorch.append(torch.nn.Softmax(1))
            else:
                linear_layer = torch.nn.Linear(elem.in_dim, elem.out_dim)
                linear_layer.weight = Parameter(elem.weights.data.clone())
                linear_layer.bias = Parameter(elem.bias.data.clone())
                model_pytorch.append(linear_layer)

        model_pytorch_ = model_pytorch
        model_pytorch = torch.nn.Sequential(*model_pytorch)
        optimizer_torch = torch.optim.SGD(
            model_pytorch.parameters(), lr=0.1, momentum=0.1)

        for i in range(50):
            test_tensor_copy = test_tensor.clone()
            test_tensor_copy.requires_grad = True
            target_tensor_copy = target_tensor.clone()

            response = model_pytorch(test_tensor_copy)
            sum_ = F.mse_loss(response, target_tensor_copy)
            grad_pytorch = torch.autograd.grad(
                sum_, test_tensor_copy, retain_graph=True)[0]

            optimizer_torch.zero_grad()
            sum_.backward()
            optimizer_torch.step()

            tensor_obj = modules.Tensor(None, require_grad=True)
            tensor_obj.data = test_tensor.clone()
            target_obj = modules.Tensor(None, require_grad=True)
            target_obj.data = target_tensor.clone()
            output = sequential_model(tensor_obj, copy_input=False)
            reducer(output, target_obj, copy_input=False)
            reducer.backward()
            optimizer.step()

            assert torch.allclose(
                output.data, response, atol=atol, rtol=rtol)
            assert torch.allclose(
                tensor_obj.grad, grad_pytorch, atol=atol, rtol=rtol)

            params_sequential_model = sequential_model.parameters()
            for idx, param in enumerate(model_pytorch.parameters()):
                print(param.shape, params_sequential_model[idx].data.shape)
                assert torch.allclose(
                    param, params_sequential_model[idx].data, atol=atol, rtol=rtol)


def test_dropout():
    """ """
    inp_tensor = modules.create_tensor_obj(torch.randn(5, 5) * 10)
    activation = activations.Dropout(inp_tensor.data.shape[1], 1)

    output = activation(inp_tensor, copy_input=False)

    # print(output.data)

    assert (output.data == 0).all()

    reducer = reducers.Sum()
    reducer(output, copy_input=False)
    reducer.backward()
    # print(inp_tensor.grad)

    assert (inp_tensor.grad == 0).all()

    inp_tensor.zero_grad()
    activation = activations.Dropout(inp_tensor.data.shape[1], 0)
    output = activation(inp_tensor, copy_input=False)
    assert torch.allclose(output.data, inp_tensor.data, atol=1e-5, rtol=1e-5)


def test_SGD():
    """ """
    default_args = {'lr': 0.1, 'momentum': 0,
                    'dampening': 0, 'weight_decay': 0,
                    'nesterov': False}

    value = 0.1

    for key in default_args.keys():
        params_copy = default_args.copy()
        if type(params_copy[key]) is bool:
            params_copy[key] = True
            params_copy['momentum'] = value
        else:
            params_copy[key] = value
        optimizer_test(optimizers.SGD, torch.optim.SGD,
                       [], params_copy,
                       atol=1e-5, rtol=1e-5)
        print('{} OK'.format(key))
