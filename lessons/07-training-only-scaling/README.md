# Session 7: scaling is a fitted part of the model

Project 2, lesson 4 of 6.

**Prerequisite:** [Session 6](../06-multiple-features/README.md).
**New:** column reductions, standardization, constant-feature handling, and a
preprocessing contract fitted using training rows only.

## Same information, very different numerical scale

The second input is now measured in units roughly 1,000 times larger. Its
generating weight is correspondingly smaller. Predictions can remain well scaled
while gradients in different weight directions have drastically different scales.
Session 2 showed why curvature affects stable learning rates.

Yes: we put both input features on a comparable scale, but we do it **one
column at a time**. Each nonconstant training column ends up with mean
approximately 0 and standard deviation approximately 1. That does not make
the columns equal or force their values into a fixed range. It makes a change
of one standard deviation count as one unit in either feature, so a feature
doesn't cause larger weight updates simply because its raw numbers are bigger.

```text
z_j = (x_j - training_mean_j) / training_scale_j
```

### Why `dim=0` gives one number per feature

`train_x` has shape `[90, 2]`: dimension 0 indexes the 90 example rows, and
dimension 1 indexes the two feature columns. `mean(dim=0)` and `std(dim=0, ...)`
tell PyTorch which dimension to **reduce**, not which dimension to keep. They
combine values down the rows, leaving a tensor of shape `[2]` with one result
per feature. Using `dim=1` would instead give one result per row (mixing the
two features), and omitting `dim` would combine all the values into one number.
In `(train_x - mean) / scale`, PyTorch broadcasts the two means and two scales
across every row, matching each statistic to its feature column.

### What standard deviation does

Subtracting the mean centers a column but doesn't change its spread.
Standard deviation (`std`) measures that spread: with `correction=0`, it is
the square root of the mean of the squared distances from the column mean.
We divide by that number to express each centered value in units of its
feature's training standard deviation. For example, with just two training rows:

```text
training rows       [[0, 1000], [2, 3000]]
column means        [1, 2000]
column stds         [1, 1000]
after centering     [[-1, -1000], [1, 1000]]
after dividing      [[-1,    -1], [1,    1]]
```

We use the population formula (`correction=0`) because we're describing the
spread of these training rows, not estimating the variance of a larger
population.

The model receives `z`, not raw `x`. This is not extra information or an
additional learned neural layer. It is a deterministic transformation whose
statistics must be saved and applied identically to later inputs.

### How `where` handles a constant feature

`scale` starts out as the vector of standard deviations. A constant training
column has standard deviation `0` and is already all zeros after centering.
Replacing its scale with `1` avoids division by zero and keeps those zeros.

```python
scale = torch.where(scale == 0, torch.ones_like(scale), scale)
```

Read `torch.where(condition, value_if_true, value_if_false)` as an
element-by-element `if/else`:

1. `scale == 0` is the condition. It gives one `True` or `False` per feature.
2. `torch.ones_like(scale)` supplies the replacement values where the
   condition is `True`. The name means "make a tensor like `scale`, but fill
   it with ones": by default it matches `scale`'s shape, data type, and device.
3. `scale` supplies the original values where the condition is `False`.

For example, if `scale` is `[0., 4.]`, the condition is `[True, False]` and the
result is `[1., 4.]`. We could also write `torch.where(scale == 0, 1, scale)`:
PyTorch broadcasts the literal `1` across the feature positions. The lesson
uses `ones_like` to show the replacement tensor explicitly, not because
`where` requires one.

### Same loss as Session 6

`nn.MSELoss()` works here just as it did in Session 6, for both training and
validation. Its default mean reduction is the same calculation as
`((predictions - targets) ** 2).mean()`: square each prediction error, then
average. Only the inputs to the model are standardized. The predictions and
targets are still compared in the original target units.

## Run and read

[Complete source](train.py)

```sh
.venv/bin/python lessons/07-training-only-scaling/train.py
```

| Line | Meaning |
|---|---|
| 1 | Import PyTorch. |
| 2 | Import the layer namespace. |
| 4 | Seed this controlled experiment. |
| 5 | Scale two random feature columns differently using broadcasting of `[2]` across `[120,2]`. |
| 6 | Generate the affine signal in original units. |
| 7 | Add noise to observations in place. |
| 8 | Separate independent feature rows into training and validation. |
| 9 | Apply the same split to targets. |
| 10 | `mean(dim=0)` reduces the row axis, leaving one mean per feature, shape `[2]`. |
| 11 | Calculate one training-only population standard deviation per feature. |
| 12 | `where` chooses 1 for constant-feature scales, avoiding division by zero; a centered constant feature then becomes zero. |
| 13 | Standardize training rows with training statistics. |
| 14 | Apply **the same** statistics to validation rows. |
| 15 | Create the affine layer over standardized inputs. |
| 16 | Configure SGD. |
| 17 | Construct the same MSE loss as in Session 6. |
| 19 | Repeat updates. |
| 20 | Clear gradients. |
| 21 | Compare predictions from standardized training features against unscaled targets. |
| 22 | Calculate gradients. |
| 23 | Update parameters. |
| 25 | Disable recording for diagnostics. |
| 26 | Calculate validation loss under the same transform. |
| 27 | Convert learned weights to raw-unit weights. See [What `raw_weight` represents](#what-raw_weight-represents). |
| 28 | Adjust the intercept for raw inputs. See [Why the bias changes](#why-the-bias-changes). |
| 30 | Print the fitted preprocessing statistics. |
| 31 | Show training column means are approximately zero after transformation. |
| 32 | Display recovered raw-unit coefficients and bias. |
| 33 | Display held-out validation error. |

The constant-feature rule is explicit, not a silent fallback for arbitrary bad
inputs. This synthetic dataset contains finite values. Handling missing values
and rejecting malformed inputs will be taught separately.

### What `raw_weight` represents

For each feature, `raw_weight` is the change in prediction when that feature
increases by one raw unit, holding the other feature fixed. `model.weight`
instead measures the change per one standardized unit.

One standardized unit spans `scale` raw units, so the learned weight is
`scale` times the raw weight for that feature. For a nonzero weight, this
means the learned weight is larger in magnitude when `scale > 1`, smaller
when `scale < 1`, and unchanged when `scale == 1`. Line 27 divides by
`scale` to convert the learned weight to the change per raw unit.

### Why the bias changes

We never normalize the bias. `model.bias` is the prediction when all
**standardized** features are zero, which happens when the raw features equal
their training means. `raw_bias` is the prediction when all **raw** features
are zero. Those are different reference points.

At raw zero, the standardized input is `-mean / scale`. The trained weights
therefore contribute `-(raw_weight * mean).sum()` on top of `model.bias`.
Line 28 folds that contribution into `raw_bias` so the raw-input formula
gives the same predictions as the standardized-input formula.

## Why validation gets the same transform

Fitting statistics on validation/test inputs would use information outside
training. Even unsupervised preprocessing is fitted information.
Normalizing each new batch independently would also change the function at
inference: an example's prediction could depend on its batch companions.

Do not expect validation column means to be exactly zero or standard deviations
to be exactly one. Differences from training are part of the data, not errors
to normalize away.

## Experiments

1. Multiply the second feature's scale by another ten and divide its generating
   coefficient by ten. Predict whether standardized training stays well behaved.
2. Before calculating statistics, replace the second training column with a
   constant. Inspect its standardized values and discuss information loss.
3. For a deliberately incorrect comparison, normalize validation with its own
   means/scales. Explain why a nice score cannot justify the changed contract.
4. Remove scaling while retaining rate 0.1. Monitor `torch.isfinite(loss)`;
   large gradients can produce divergence. Stop the experiment if nonfinite
   values appear; do not hide them or replace them with zeros.

## Checkpoint

Why do normalized coefficients differ from raw coefficients? Must targets also
be standardized? What must accompany weights when saving this model?

<details>
<summary>Worked answers</summary>

Weights multiply transformed units, so scaling changes their numerical
interpretation. Target standardization is optional and would add an inverse
output transform; we do not use it here. Save the training means/scales, feature
order and units, architecture, and parameters. Weights alone no longer specify
raw-input predictions.

</details>

[Next: train on these same standardized examples in mini-batches](../08-mini-batches/README.md).
[Course map](../../CURRICULUM.md).
