# Validation loss

Training loss is the mean of the logged optimizer steps. Validation loss is the mean token cross-entropy on the same 16 held-out validation articles at each screen step. Lower is a better fit to those articles. It is not the selection score.

| Steps | Mean training loss | Validation loss at the right edge |
| --- | ---: | ---: |
| 1–100 | 2.228 | 2.140 at step 100 |
| 101–215 | 2.084 | 2.076 at step 215 |
| 216–429 | 1.914 | 2.055 at step 429 |
| 430–644 | 1.786 | 2.071 at step 644 |

The mean of all 644 logged training losses is 1.950. Training loss kept falling through epoch 3. Validation loss fell through step 429 and then rose slightly at steps 500, 600, and 644. The gap between the falling training loss and the validation loss widened after epoch 2.
