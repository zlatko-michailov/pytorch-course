# Session 3: layers, loss objects, and an optimizer

Project 1, lesson 3 of 3.

**Review:** [Session 2](../02-inspect-gradients/README.md)'s gradient formulas,
clearing gradients, and updates. **New:** `nn.Module`, `nn.Linear`, parameter
registration, `MSELoss`, SGD, and an explicit batch/feature shape.

## Same model, different packaging

We are not adding expressive power. This script must solve exactly the same line.
PyTorch now keeps the learnable weight and bias inside a **layer object** instead
of separate variables. Think of `nn.Linear` as a class whose instance contains
learnable fields and implements a callable forward calculation.

Calling `model(inputs)` invokes the layer's forward calculation through the
module's call machinery. Prefer it to calling `model.forward(inputs)` directly.

## What are the model's parameters?

A **model parameter** is a value in the model that training adjusts to improve its
predictions. In our model `prediction = weight*x + bias`, the parameters are the
weight (the line's slope) and bias (its intercept). They are the same two values
we trained in Sessions 1 and 2, now stored as `model.weight` and `model.bias`.
Training should bring them close to `2` and `1`, respectively.

PyTorch stores these as `nn.Parameter` objects: tensors marked as model parameters,
with gradient tracking enabled by default. Here each tensor contains one
learnable number; larger linear layers contain many weights and biases.
The inputs and targets are data, not model parameters. The learning rate is a
**hyperparameter**: a setting we choose, not a value this training loop learns.

`nn.Module` is the base class for layers and networks. It tracks **registered
parameters**, meaning parameters attached to the module or its child modules.
`nn.Linear` registers its weight and bias automatically.
`model.parameters()` returns an iterator over these parameter tensors; here it
yields `model.weight` and `model.bias`. It does not return the input data,
predictions, or gradients. Passing it to an optimizer gives that optimizer
references to the actual tensors in the model, not copies.

## What does an optimizer do?

An **optimizer** is an object that applies a rule for changing model parameters
to try to reduce the loss. Our rule uses the gradients calculated in Session 2:
a gradient tells us how the loss changes with a parameter, so we take a step in
the opposite direction. The **learning rate** controls the size of that step.

For each parameter, plain gradient descent applies:

```text
parameter_next = parameter_current - learning_rate * parameter.grad
```

The optimizer replaces our manual weight and bias updates. It does **not**
calculate predictions, choose the loss, or perform backpropagation.
Constructing it does not train the model; calling `optimizer.step()` applies an
update using the gradients currently stored in the parameters' `.grad` fields.
The training loop keeps the same division of work:

1. `optimizer.zero_grad(set_to_none=True)` clears old gradients, not the weights
   and bias.
2. `model(inputs)` and `loss_function(predictions, targets)` calculate predictions
   and their loss with the current parameters.
3. `loss.backward()` calculates and stores the loss gradients.
4. `optimizer.step()` changes the parameters using those gradients.

## What is SGD, and why use it here?

**SGD** stands for **stochastic gradient descent**. Gradient descent is the update
rule above. "Stochastic" refers to estimating the gradient using a randomly
selected example or small batch of examples instead of the entire dataset.
We will introduce small batches later; **this script uses all five examples for
every update**, so it performs full-batch gradient descent despite the PyTorch
optimizer's name. `torch.optim.SGD` uses the gradients we supply; it does not
select examples or introduce random sampling itself.

```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
```

This selects the SGD update rule, gives it the layer's weight and bias, and sets
the learning rate to `0.1`. We leave momentum (using past updates) and weight
decay (an extra term pulling parameters toward zero) at their default zero
values. With these additions disabled, SGD applies exactly the manual update
from Sessions 1 and 2. We choose it to make that equivalence visible, not because
it is always the best optimizer.

For example, Session 2 found gradients of `-8` for the weight and `-2` for the
bias when both parameters were zero. The first `optimizer.step()` therefore gives:

```text
weight_next = 0 - 0.1 * (-8) = 0.8
bias_next   = 0 - 0.1 * (-2) = 0.2
```

Subsequent iterations recompute predictions and gradients at the updated values.
The optimizer does not know that the desired weight and bias are `2` and `1`;
it follows the gradients. A learning rate that is too large can still make
training oscillate or diverge, as we saw in Session 2.

The correspondence with the earlier code is:

```text
Old                         New
weight*x + bias              model(x)
mean((prediction-y)^2)       loss_function(prediction, y)
weight.grad = None, ...      optimizer.zero_grad(set_to_none=True)
loss.backward()              loss.backward()   [unchanged]
manual no_grad updates       optimizer.step()
```

## Shapes are part of the interface

`nn.Linear(in_features, out_features)` acts on the **last dimension**.
Here five rows are five examples; each row contains one feature.

```text
inputs       [5, 1]
weight       [1, 1]  (output features, input features)
bias         [1]
predictions  [5, 1]
targets      [5, 1]
```

For a matrix batch it computes `inputs @ weight.T + bias`. Unlike elementwise
`*`, `@` denotes matrix multiplication. The bias is broadcast across rows.
Keep predictions and targets identically shaped: `[5,1]` and `[5]` can broadcast
to a wrong `[5,5]` error calculation without the intended per-example alignment.

## Run and read every line

[Complete source](train.py)

```sh
.venv/bin/python lessons/03-layers-and-optimizers/train.py
```

| Line | Meaning |
|---|---|
| 1 | Import the PyTorch module. |
| 2 | Import its `nn` namespace, which contains layer and loss classes. |
| 4 | Construct a `[5,1]` floating-point tensor using nested Python lists. |
| 5 | Generate targets with that same shape. |
| 6 | Construct one affine layer, one input feature to one output feature. Its learnable parameters, `model.weight` and `model.bias`, are initially randomized by PyTorch. |
| 7 | Disable recording while replacing that initialization. |
| 8 | `.zero_()` modifies the existing weight tensor in place. A trailing underscore usually marks an in-place tensor method. |
| 9 | Zero the bias too, matching Session 1's initial conditions. |
| 11 | Create a loss object. Its default reduction averages all elementwise squared errors. |
| 12 | Create a stochastic gradient descent (SGD) optimizer holding references to the layer's weight and bias. With learning rate 0.1 and no momentum or weight decay, it replaces the earlier manual updates; constructing it changes no parameters. |
| 14 | Repeat 60 training updates. |
| 15 | Set the optimizer's parameters' old gradient buffers to `None`. |
| 16 | Evaluate the layer on all five inputs. This records a differentiable graph. |
| 17 | Compare predictions and targets through the MSE loss object. |
| 18 | Calculate the loss derivatives and store them in `model.weight.grad` and `model.bias.grad`; this does not change the parameters. |
| 19 | Subtract `0.1 * parameter.grad` from each parameter. These gradients use all five examples, so this is a full-batch update. The optimizer handles the update bookkeeping without recording ordinary parameter updates in autograd. |
| 21 | Disable recording for final measurements and inference. |
| 22 | Evaluate the final training MSE after the last update. |
| 23 | Predict a `[2,1]` output for a `[2,1]` input batch. |
| 25 | Convert the weight's shape to a tuple for display. |
| 26 | Display the bias's shape. |
| 27 | Extract scalar parameter values for display; `.item()` is valid because each contains one element. |
| 28 | Display the final scalar loss. |
| 29 | Display predictions as a nested list, preserving the row/feature layout. |

Zero initialization is used to isolate this refactoring. Do not copy it to all
hidden layers later: identical hidden units can fail to break symmetry.

## Experiments

1. Compare the final outputs with Session 1. They should agree to floating-point
   tolerance. The abstraction has not changed the mathematical task.
2. Remove the zeroing block and run twice. The initialization is now random.
   Then put `torch.manual_seed(7)` immediately before constructing the layer.
   It seeds PyTorch's random generator; reproducibility is distinct from quality.
3. Construct `nn.Linear(1, 1, bias=False)` and remove references to `model.bias`.
   Predict the residual error: no slope can make the output at input zero equal
   one. A parameter omitted from the architecture cannot be learned.
4. Change only the rate to `0.5`. The optimizer does not protect you from the
   oscillation derived in Session 2.

## Checkpoint

What are this model's parameters, and how do they differ from the learning rate?
What does SGD stand for, and are this script's updates stochastic?
What does SGD replace? Does it replace backpropagation? Why is the input now
two-dimensional? Why must every learnable layer be registered with a module or
explicitly supplied to an optimizer?

<details>
<summary>Worked answers</summary>

The weight and bias are model parameters learned during training; the learning
rate is a hyperparameter we choose. SGD means stochastic gradient descent, but
this script uses the entire dataset at each step, making its updates full-batch
rather than stochastic. We choose plain SGD because it reproduces our manual
gradient-descent updates. It applies an update using existing gradients;
`backward()` still calculates them. The last input dimension is the feature
dimension, with the preceding dimension indexing examples. Registration makes
parameters discoverable through `parameters()` and, later, `state_dict()`.
An optimizer cannot update a parameter it was never given.

</details>

**Project 1 is complete.** We can fit a model, explain the updates, and express
the same computation through standard PyTorch objects. This does not yet prove
generalization. [Next: noisy measurements](../04-noise-and-baselines/README.md).
[Course map](../../CURRICULUM.md).
