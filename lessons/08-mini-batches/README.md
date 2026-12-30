# Session 8: an epoch can contain many updates

Project 2, lesson 5 of 6.

**Prerequisite:** [Session 7](../07-training-only-scaling/README.md).
**New:** a dataset interface, a data loader, mini-batches, shuffling, epochs,
and correctly weighted loss aggregation.

## Why not always use all examples?

An entire dataset may not fit in memory, and a small batch can provide a useful
gradient estimate much sooner than a full pass. Mini-batch gradients fluctuate:
the learning process is no longer exactly Session 2's deterministic full-batch
recurrence.

This lesson starts with the **same data and preprocessing as Session 7**:
120 examples with differently scaled features, split into 90 training rows
and 30 validation rows. We fit `mean` and `scale` once on all 90 training rows,
then use them for training, validation, and new inputs. We don't refit them
inside each batch.

What changes is how often we update the same `nn.Linear(2, 1)` model. Session 7
computed one update from all 90 training rows at a time. Here each update
uses a smaller group of those same standardized rows.

## From examples to batches to updates

```python
dataset = TensorDataset(normalized_train, train_y)
loader = DataLoader(dataset, batch_size=16, shuffle=True)
```

`TensorDataset` treats matching rows of its tensors as one example:
`dataset[i]` returns `(normalized_train[i], train_y[i])`. `len(dataset)` is 90.
It gives you one pair at a time; it doesn't decide their order or group them.

`DataLoader` groups those pairs into **mini-batches**. `batch_size=16` on
line 17 asks for up to 16 examples per batch. `shuffle=True` uses a new
shuffled order of example indices on each pass through the loader: the input
row and its target always move together. Validation rows aren't in this loader.

`for batch_x, batch_y in loader` unpacks each batch into feature and target
tensors. For a full batch, `batch_x` has shape `[16, 2]` (two features per
example) and `batch_y` has shape `[16, 1]` (one target per example).
The inner loop clears the previous gradients, predicts and computes loss
on this batch, backpropagates, and calls `optimizer.step()` once. So the
model is updated **once per batch**, not once per example or once per epoch.

An **epoch** is one pass through the training dataset. The outer loop starts
a new pass each time. PyTorch keeps the final short batch by default
(`drop_last=False`), so 90 training examples give five full batches of 16 and
one short batch of 10. That's **6 updates per epoch**, or **180 updates in
30 epochs**. The learning rate here is `0.05` instead of Session 7's `0.1`;
the two runs aren't a controlled comparison of model quality.

## Run and read

[Complete source](train.py)

```sh
.venv/bin/python lessons/08-mini-batches/train.py
```

| Line | Meaning |
|---|---|
| 1 | Import PyTorch. |
| 2 | Import layers/losses. |
| 3 | Import dataset and batching utilities. |
| 5 | Seed data generation, initialization, and loader shuffling. |
| 6 | Generate the same 120 two-feature rows as in Session 7. |
| 7 | Generate the signal in original units. |
| 8 | Add observation noise. |
| 9 | Split inputs into 90 training and 30 validation rows. |
| 10 | Split targets at the same boundary to preserve the pairs. |
| 11 | Fit one mean per feature using only the training rows. |
| 12 | Fit one population standard deviation per feature using only the training rows. |
| 13 | Replace zero scales with `1` to avoid division by zero. |
| 14 | Standardize the training inputs once, before batching. |
| 15 | Apply the same transform to validation inputs. |
| 16 | Pair each standardized training row with its original target. |
| 17 | `DataLoader` uses `batch_size=16` and shuffles the training example order each epoch. |
| 18 | Construct the affine model. |
| 19 | Configure SGD at a smaller rate for noisy batch gradients. |
| 20 | Construct mean-reduced MSE. |
| 22 | Iterate over 30 complete passes through the training dataset. |
| 23 | Reset the running squared-error total for this epoch. |
| 24 | Get the next batch and unpack it into feature and target tensors. |
| 25 | Clear gradients before **every batch update**, not just each epoch. |
| 26 | Compute the mean squared error for this batch. |
| 27 | Differentiate that batch loss. |
| 28 | Update parameters immediately after this batch. |
| 29 | Add this batch's squared-error sum using its actual size. |
| 30 | Log the first epoch and then every tenth epoch. |
| 31 | Divide the epoch total by the training example count. |
| 33 | Disable gradient tracking for the diagnostics. |
| 34 | Evaluate all 30 held-out validation rows with the final model. |
| 35 | Convert the weights to original input units for reporting. |
| 36 | Convert the bias to the raw-input reference point. |
| 37 | Make an example row in the original feature units. |
| 38 | Standardize the example with the training statistics and predict. |
| 40 | Show the training input, weight, and example output shapes. |
| 41 | Report the fitted training means and scales. |
| 42 | Report the standardized training means. |
| 43 | Report the learned coefficients and bias in the original input units. |
| 44 | Report validation MSE. |
| 45 | Report the example prediction, which should be near 5. |

The fitted means and scales match Session 7 because the training rows didn't
change. The learned coefficients and validation MSE need not match exactly
because the updates changed. The example uses `[0.5, -1000.0]` rather than
Session 6's `[0.5, -1.0]` because the second feature is now in units scaled
by 1,000; the expected prediction is near 5 in both cases.

## Why the loss total uses the actual batch size

`nn.MSELoss()` returns the **mean** squared error for a batch. If we gave the
six batch means equal weight, the last 10 examples would count as much as a
full batch of 16. That would give each example in the last batch more weight.

`loss.item()` gets the batch mean as a Python number for logging.
Multiplying by `len(batch_x)` (16 for a full batch, 10 for the last one)
recovers the sum of squared errors for that batch because there is one target
per example. Add those sums and divide by `len(dataset)` (90) to give each
training example equal weight. This weighting affects **only the reported
epoch loss**; backpropagation still uses the batch mean.

The logged training loss is an **online** average: different batches were
predicted at different parameter values. It is not exactly the final model's
loss over the whole training set. A separate no-gradient pass would measure that.

For multiple output elements or masked targets, the proper denominator must
match what the loss averages. "Always multiply by batch size" is not a universal
metric-aggregation rule.

## Experiments

1. Change `batch_size` on line 17 to compare 1, 16, and 90 at a fixed epoch
   count. All three visit the same number of examples. How many updates does
   each do?
2. Set `batch_size=17`. The last batch now has five examples. Check that the
   weighted-average denominator is still 90.
3. Set `shuffle=False`. Will every synthetic task fail? No. Discuss situations
   where sorted examples make fixed-order updates particularly problematic.
4. Clear gradients only once per epoch as an intentional bug. Explain why later
   updates now use sums of gradients evaluated at different parameter values.

## Checkpoint

Which object owns examples, which forms batches, and which updates parameters?
Does `shuffle=True` shuffle targets separately from inputs? How many
updates occur when 81 examples use batch size 16 without dropping the last batch?

<details>
<summary>Worked answers</summary>

Dataset, loader, and optimizer have distinct jobs. Shuffling uses example indices,
so paired features and labels remain aligned. There are six updates for 81
examples, with a final batch of one. `drop_last=True` would change both the visit
count and which examples contribute, so it is not used to conceal that batch.

</details>

[Next: save and reload this mini-batch-trained model](../09-save-and-load/README.md).
[Course map](../../CURRICULUM.md).
