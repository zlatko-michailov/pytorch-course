# Session 9: a model must survive its training process

Project 2, lesson 6 of 6.

**Builds directly on:** [Session 8: mini-batches](../08-mini-batches/README.md),
which uses the data and [training-only scaling from Session 7](../07-training-only-scaling/README.md).

**Learning goal:** Save a trained predictor, then use it in a fresh Python
process without retraining. By the end, you should be able to explain what
needs to be saved, how to restore it, and how to check that the restored
predictor gives the same outputs.

## What stays the same as Session 8?

The training code through the example prediction is the same as Session 8.
It generates the same 120 examples, fits the scaler on the same 90 training
rows, and uses the same 30 validation rows. It trains the same `nn.Linear(2, 1)`
for 30 epochs with `batch_size=16` and learning rate `0.05`. Everything printed
through the example prediction should match Session 8.

The new work starts **after training**. We generate 30 separate test examples,
use the frozen model and the same fitted preprocessing to score them, and
compare against predicting the training target mean for every test example.
The test data uses its own random generator so changing the number of training
epochs would not change which examples are in the test set.
Validation is for checking the model during development; the test score is a
final check after the choices are fixed. Don't use that score to tune the model
or its preprocessing.

## What counts as the saved model?

The checkpoint is a dictionary written to disk with `torch.save()`. It stores:

- `state`: `model.state_dict()`, which contains `weight` and `bias` for this layer.
- `mean` and `scale`: the fitted values needed to apply the same input
  standardization as in Session 7. We save the layer's actual parameters,
  not the raw-unit coefficients printed for interpretation.
- `features`: the expected column order, `reading_a` then `reading_b`.
  The caller must supply columns in that order and in their original units;
  a shape check cannot detect two swapped columns.

`torch.load()` returns the object we gave `torch.save()`: here, the whole
checkpoint dictionary with `state`, `mean`, `scale`, and `features`. It does
not return a model. `loaded["state"]` contains the layer's parameter tensors,
not the layer that knows how to use them. `nn.Linear(2, 1)` defines that layer,
and `load_state_dict()` copies the saved values over its initial parameters.

We could load the state into any existing compatible layer. In `train.py`,
we create a separate `restored_model` so we can compare it against the
original; in `predict.py`, there is no existing model because it runs in a
fresh process. For the round-trip check, `expected` uses the original model
and preprocessing, while `actual` uses `restored_model` and the saved
preprocessing on the same test inputs. The check compares the predictions
row by row. It also computes `Restored test MSE`
against the same `test_y` targets and checks that it matches `Final test MSE`
to floating-point tolerance. Matching MSE alone would not prove that the
individual predictions match.

## Run two separate programs

[Training source](train.py), [inference source](predict.py).

```sh
.venv/bin/python lessons/09-save-and-load/train.py
.venv/bin/python lessons/09-save-and-load/predict.py
```

The second command does not train, download anything, or inspect target values.
It loads the checkpoint, standardizes two new raw input rows using the saved
`mean` and `scale`, and prints their predictions.
If no checkpoint exists it raises an explicit error instead of pretending to infer.
Both programs locate artifacts relative to the course, not the shell's current
directory. Training writes `artifacts/09-save-and-load/model.pt`.

## Training source, every nonblank line

| Line | Meaning |
|---|---|
| 1 | Import standard-library `Path`, an object-oriented filesystem-path API. |
| 2 | Import PyTorch. |
| 3 | Import layers and losses. |
| 4 | Import dataset and batching utilities. |
| 6 | Seed data generation, initialization, and loader shuffling. |
| 7 | Generate the same 120 two-feature rows as in Sessions 7 and 8. |
| 8 | Generate the affine signal. |
| 9 | Add independent observation noise. |
| 10 | Split inputs into 90 training and 30 validation rows. |
| 11 | Split targets at the same boundary. |
| 12 | Fit feature means on training rows only. |
| 13 | Fit feature scales on training rows only. |
| 14 | Replace zero scales with `1` to avoid division by zero. |
| 15 | Standardize training inputs with the fitted statistics. |
| 16 | Apply the same transform to validation inputs. |
| 17 | Pair each standardized training row with its original target. |
| 18 | Group training examples into batches of up to 16 and shuffle each epoch. |
| 19 | Construct the same two-input, one-output layer as in Session 8. |
| 20 | Set up SGD with learning rate `0.05`. |
| 21 | Construct MSE loss. |
| 23 | Run the same 30 epochs as in Session 8. |
| 24 | Reset the running squared-error total for this epoch. |
| 25 | Unpack the next batch into feature and target tensors. |
| 26 | Clear gradients before each batch update. |
| 27 | Compute the mean squared error for this batch. |
| 28 | Calculate gradients. |
| 29 | Update parameters immediately after this batch. |
| 30 | Add the batch's squared-error sum using its actual size. |
| 31 | Log the first epoch and then every tenth epoch. |
| 32 | Divide the epoch total by the training example count. |
| 34 | Disable gradient tracking for the diagnostics. |
| 35 | Evaluate on validation rows. |
| 36 | Convert the weights to original input units for reporting. |
| 37 | Convert the bias to the raw-input reference point. |
| 38 | Use the same raw example row as in Session 8. |
| 39 | Standardize the example and predict. |
| 41 | Show the training input, weight, and example output shapes. |
| 42 | Print the fitted training means and scales. |
| 43 | Print the standardized training means. |
| 44 | Report the raw-unit weights and bias. |
| 45 | Report validation MSE. |
| 46 | Report the example prediction. |
| 48 | Seed a separate random generator for test data. |
| 49 | Generate 30 fresh test rows with that generator. |
| 50 | Generate test targets with the same affine rule. |
| 51 | Add independent test noise using the test generator. |
| 52 | Standardize the test inputs using the training statistics. |
| 54 | Disable gradient tracking for final testing. |
| 55 | Predict on test rows and keep the outputs for the reload check. |
| 56 | Compute the final model's test MSE. |
| 57 | Use `expand_as` to supply the same training target mean as the prediction for every test row. |
| 58 | Report the final model's test MSE. |
| 59 | Report the constant baseline's MSE on the same test rows. |
| 61 | Resolve the checkpoint path relative to this script's course directory. |
| 62 | Create the checkpoint's parent directory if needed. |
| 63 | Put the layer state, fitted preprocessing, and feature order into one dictionary. |
| 64 | Write the dictionary to a local checkpoint. |
| 65 | Construct `restored_model` as a fresh layer with the same architecture. |
| 66 | Load the checkpoint dictionary onto CPU using restricted deserialization. |
| 67 | Copy the parameters from `loaded["state"]` into `restored_model`. |
| 68 | Disable gradient tracking for the reload check. |
| 69 | Predict on the same raw test inputs using the restored model and saved statistics. |
| 70 | Compute MSE from the restored predictions and the same test targets. |
| 71 | Check that the restored predictions match the original ones to floating-point tolerance. |
| 72 | Check that the restored test MSE matches the original test MSE. |
| 73 | Report the restored model's test MSE. |
| 74 | Report the verified checkpoint path. |

Only load checkpoints you trust. `weights_only=True` is a safer loading interface,
not permission to accept arbitrary untrusted artifacts.

## Inference source, every nonblank line

| Line | Meaning |
|---|---|
| 1 | Import path operations. |
| 2 | Import PyTorch. |
| 3 | Import the architecture class. |
| 5 | Locate the course checkpoint deterministically. |
| 6 | Check the required artifact exists. |
| 7 | Raise a specific actionable error if it does not. |
| 8 | Load tensor/simple metadata on CPU with restricted deserialization. |
| 9 | Rebuild the architecture without training it. |
| 10 | Restore its learned values. |
| 11 | Define two raw-input examples in saved feature order. |
| 12 | Check rank, feature count, and finiteness. `or` short-circuits; a bad rank is rejected before indexing its second dimension. |
| 13 | Reject a violated contract rather than returning a plausible number. |
| 14 | Disable graph tracking. |
| 15 | Normalize with saved training statistics and run inference. |
| 16 | Show the feature-order contract. |
| 17 | Display predictions without changing any parameters. |

## Experiments and checkpoint

Change only the inference inputs and predict the direction of the outputs.
Temporarily omit normalization: explain why equal-shaped code now predicts the
wrong function. Move the checkpoint aside, run inference, and inspect the
actionable failure; restore it afterward.

Why does a fresh `nn.Linear(2,1)` not know the learned rule? Why is preprocessing
in the artifact? Does an optimizer need to be constructed for inference?

<details>
<summary>Worked answers</summary>

Construction defines the architecture but initializes new weights. Loading
restores the fitted state. Preprocessing is part of the raw-input function, and
an inference-only process needs neither gradients nor an optimizer. Resuming
training would be a different contract and might also require optimizer state.

</details>

**Project 2 complete:** we can fit noisy multifeature regression, compare fairly,
keep data roles distinct, batch updates, and reproduce inference.
[Next: classification scores](../10-logits-and-probabilities/README.md).
[Course map](../../CURRICULUM.md).
