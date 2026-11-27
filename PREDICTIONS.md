# Predictions written before running q2.py (commit this file first)

## Q2(a) fairness criterion
Parameters within 10% (MLP 1.71M, CNN 1.61M; the MLP gets slightly more), same 45k/5k split,
no augmentation, same optimiser (AdamW, lr 1e-3, cosine), batch 128, 20 epochs, same seed,
each model's checkpoint chosen by its own best validation accuracy, test set used once.

## Q2(b) fixed pixel permutation
MLP: accuracy unchanged (within about 1 point), because a fully connected layer does not
care about the order of its inputs.
CNN: large drop, to about MLP level or below, because its 3x3 filters no longer see
neighbouring pixels.
If the CNN keeps most of its lead, my explanation in (a) is wrong.

## Q2(c) tile shuffle (E1 local texture vs E2 global shape)
E1 predicts a gradual drop as tiles get smaller and a retrained CNN that stays well above
the MLP. E2 predicts a sharp drop as soon as the layout is broken, even after retraining.
