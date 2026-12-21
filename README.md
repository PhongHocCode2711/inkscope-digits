# InkScope

Draw a digit and see the 64 values a neural network uses to classify it. Then pick any cell in a confusion matrix and inspect the actual handwriting behind the number.

[Draw a digit](https://phonghoccode2711.github.io/inkscope-digits/) · [Inspect the errors](https://phonghoccode2711.github.io/inkscope-digits/#evaluation) · [Training code](train.py) · [Browser inference](docs/network.js)

[![A handwritten 2 on the drawing pad and the corresponding 8 by 8 model input](screenshots/drawing.png)](https://phonghoccode2711.github.io/inkscope-digits/)

## What the model learned

The official UCI split separates writers. Training uses 3,823 examples from 30 people. Another 13 people contributed the 1,797 test images. Both methods use exactly the same split.

| Classifier | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Nearest class centroid | 1,606 | 89.37% | 0.8937 |
| Neural network | 1,726 | **96.05%** | **0.9604** |

The network made **71 mistakes**. On the [evaluation screen](https://phonghoccode2711.github.io/inkscope-digits/#evaluation), select row **8**, column **1** to browse the 11 eights predicted as ones. Click a diagonal count to inspect correct examples too. The browser recomputes all predictions and checks the matrix against the [exported metrics](docs/metrics.json).

[![Eleven eights were predicted as ones. The first is test image 124.](screenshots/matrix.png)](https://phonghoccode2711.github.io/inkscope-digits/#evaluation)

### Read one digit in the confusion matrix

Open the [evaluation screen](https://phonghoccode2711.github.io/inkscope-digits/#evaluation) and focus on **8**. The diagonal count is 155. The two questions below use different totals from the [exported matrix](docs/metrics.json).

| Question | Calculation | Result |
| --- | --- | ---: |
| Of all actual eights, how many did the network find? | Recall = 155 / 174 in row 8 | 89.08% |
| Of all predictions of eight, how many were correct? | Precision = 155 / 162 in column 8 | 95.68% |

The 19 missed eights were classified as 1 (11 images), 9 (7) or 5 (1). Select those three cells in row 8 to compare the handwriting. The seven false positives are in column 8 outside the diagonal.

### Implementation

- **Training.** A NumPy implementation of a 64 → 96 → 10 network with ReLU, softmax cross-entropy and Adam. Mini-batches receive slight pixel noise and contrast variation. Weights are rounded to six decimals before evaluation and export.
- **Baseline.** Average all training images of each class, then choose the class with the smallest squared Euclidean distance to the input.
- **Inference.** JavaScript crops the ink, centers it, estimates coverage by supersampling and quantizes the 8 × 8 input to the same 17 intensity levels as the test images. Everything runs locally in the tab. There is no upload endpoint.
- **Limits.** The dataset score applies to the supplied test images. Freehand drawings differ in thickness and proportions. Softmax scores are uncalibrated and the model always chooses a digit, even for an unrelated shape.

## Run locally

The browser loads the exported model directly. Training is optional.

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [localhost](http://127.0.0.1:8000/). Draw with a mouse or touchscreen, or choose one of the five example strokes.

## Reproduce and verify

Use Python 3.12 and Node.js 22 or newer. The training command downloads the UCI archive and checks both input files. For an offline run, pass `--archive path/to/optdigits.zip`. Pass `--out artifacts` to keep a separate export.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python train.py
node --test
```

The Python suite checks backpropagation numerically against central differences. The JavaScript suite verifies the full test confusion matrix, input handling and score normalization. Seed 2711 fixes the training order and initialization. Floating-point differences across NumPy builds may affect retraining. The committed model fixes the displayed results.

For the optional end-to-end checks, install Playwright in the project directory.

```sh
npm install --no-save --package-lock=false playwright
npx playwright install chromium
node tools/check-ui.mjs
```

Pass `--live` to exercise the deployed site or `--screenshots` to refresh the images. The script runs at widths of 1,280, 390 and 320 pixels.

## Data and attribution

E. Alpaydin & C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The test images in [digits.json](docs/digits.json) use one label and 64 base-17 intensity values per row. Training produces new model weights and metrics. Draw-pad examples are original vector paths.

Built with Codex assistance.
