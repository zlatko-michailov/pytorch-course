# Session 4: imperfect measurements and a baseline

Project 2, lesson 1 of 6.

**Prerequisite:** [Session 3](../03-layers-and-optimizers/README.md).
**Review:** affine models, MSE, SGD. **New:** synthetic noise, random seeds,
constant baselines, and the distinction between a latent signal and observations.

## Why fitting a perfect line was too easy

A sensor rarely reports the exact quantity we want. We will generate observations
as `target = 2*x + 1 + noise`, with independent zero-mean Gaussian noise of standard
deviation `0.3`. The model sees observations, not the separate noise values.

The underlying signal is still linear. A line cannot fit every noisy observation
exactly, nor should exact interpolation be our goal.

We are simulating this mechanism, not claiming all real errors are Gaussian,
independent, zero-mean, or constant in scale.

## Use the training mean as a baseline

The **constant baseline** ignores `inputs` and predicts the same value for every
example. We use the mean of the noisy training targets because it minimizes the
training MSE among all constant predictions. Differentiating `mean((c-y)^2)` with
respect to the constant `c` gives `2*(c-mean(y))`, which vanishes at `c=mean(y)`.

`targets` has shape `[80, 1]`: 80 examples with one target value each.
`constant_prediction = targets.mean()` averages over both dimensions and
returns a **scalar tensor** with shape `[]`, not a tensor of 80 predictions.
When PyTorch evaluates `constant_prediction - targets`, it broadcasts that
scalar: it computes prediction minus target for each example, producing 80
residuals in a tensor of shape `[80, 1]`. Squaring those residuals and averaging
them gives `baseline_mse`, another scalar.

## Interpret `fitted_mse` and `signal_mse`

`fitted_mse` is the model's **final training MSE**. After the last SGD update,
the script recomputes the model's predictions and compares them with the noisy
training targets. In statistics and machine learning, **fitting** a model means
choosing its parameters from data. Here, SGD fits the line by adjusting its
weight and bias to reduce training MSE. If `fitted_mse` is lower than
`baseline_mse`, the trained line predicts these observations better than the
best constant predictor. That does not tell us how it will do on new data.

`signal_mse` answers a different question: **what error would we get if we
predicted with the true noiseless line?** It compares `signal` (`2*x + 1`)
with the same noisy targets, not with the model's predictions. Since
`targets = signal + noise`, the residual is just the negative of the added
noise, so `signal_mse` is the average squared noise in this sample. Its expected
value is `0.3^2 = 0.09`; a sample of 80 need not give exactly that number.

This gives us a reference for how much error comes from the measurements even
when the underlying line is known. It is not a lower bound on training MSE:
the trained line can score slightly better by shifting or tilting to match
accidental patterns in this sample's noise. That does not mean it recovered the
underlying signal better. We can calculate `signal_mse` here because we generated
the data and know the noiseless values; real measurements usually do not come
with that reference.

## Run the complete example

[Full source](train.py)

```sh
.venv/bin/python lessons/04-noise-and-baselines/train.py
```

## Every nonblank line

| Line | Meaning |
|---|---|
| 1 | Import PyTorch. |
| 2 | Import its layer/loss namespace. |
| 4 | Seed PyTorch's random generator so repeated runs use the same synthetic noise and initialization. |
| 5 | Make 80 evenly spaced values; `.unsqueeze(1)` inserts an axis, turning `[80]` into `[80,1]`. |
| 6 | Compute the noiseless signal, available only because we designed this experiment. |
| 7 | `randn_like` returns independent standard-normal samples with the signal's shape/type; scale them and add them to the signal. |
| 8 | Average all 80 training targets into a scalar tensor of shape `[]`. This is the single prediction used for every input. |
| 9 | Broadcast that scalar against the `[80, 1]` targets, square the resulting residuals, and average them to get the baseline's training MSE. |
| 11 | Construct the one-input affine model. |
| 12 | Register its parameters with SGD. |
| 13 | Construct MSE loss. |
| 15 | Perform 120 updates. |
| 16 | Clear parameter gradients. |
| 17 | Compute predictions and MSE in one expression. |
| 18 | Calculate fresh gradients. |
| 19 | Update the parameters. |
| 21 | Disable tracking for measurements. |
| 22 | Recompute predictions using the model's weight and bias after the last update. |
| 23 | Calculate `fitted_mse`, the final model's MSE against the noisy training targets. |
| 24 | Calculate `signal_mse`, the noiseless signal's MSE against the same targets, which equals the sample's average squared noise. |
| 26 | Print `baseline_mse`, the constant predictor's training MSE. |
| 27 | Print `fitted_mse`, the trained line's final training MSE. |
| 28 | Print `signal_mse`, the average squared noise in this sample. |
| 29 | Print `model.weight`, the learned slope; it need not be exactly 2. |
| 30 | Print `model.bias`, the learned intercept; it need not be exactly 1. |

The model has two parameters despite having 80 examples. Increasing the example
count does not increase its capacity.

## Experiments

1. Change noise scale `0.3` to `0.0`. Predict the final loss and coefficients.
2. Change it to `1.0`. Predict `signal_mse` *in expectation*,
   not an exact observed number. Do longer training runs remove independent noise?
3. Change the seed and record three runs. Are coefficient differences evidence of
   a bug, or can noisy samples imply different best-fitting lines?
4. Replace `targets.mean()` with `0.0`. Why is this a weaker constant baseline?

Do not select a noise seed because it makes your model look better.

## Checkpoint

Why can `fitted_mse` be below `signal_mse`? Which quantity has an expected value
of `0.09`, and why might the printed value differ? Does beating the mean
establish that future sensor predictions will work?

<details>
<summary>Worked answers</summary>

Fitting adjusts the line to this finite sample, including accidental noise
correlations. The average squared noise estimates its variance but varies with
sampling. A training score does not test new measurements; next session creates
separate data roles before we use scores for model decisions.

</details>

**Design habit:** define a meaningful baseline and understand the observation
mechanism before enlarging a network.
[Next: held-out data](../05-held-out-data/README.md). [Course map](../../CURRICULUM.md).
