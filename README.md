# Training Loop Inspector

A small, fully instrumented PyTorch language-model training loop. The project does not treat a falling loss as sufficient evidence: it independently checks a gradient, exposes a subtle accumulation error, records gradient norms, measures throughput, and shows exactly how three floating-point formats store the same number.

[Open the executed notebook](training_loop_inspector.ipynb) · [Run in Colab](https://colab.research.google.com/github/tanmays369/training-loop-inspector/blob/main/training_loop_inspector.ipynb)

The committed notebook has already been run from top to bottom. Its outputs and plots are retained so every reported result can be inspected without executing code.

## What is inside

The model is deliberately small: token embedding → GRU → vocabulary projection. It predicts the next token in variable-length modular counting sequences. Padding is ignored by the loss, which makes unequal token counts explicit rather than hiding them behind fixed-size tensors.

The notebook answers six questions:

1. What shape does every tensor have during one training step?
2. Does one gradient from `backward()` agree with an independent numerical estimate?
3. What changes when unequal micro-batches are combined incorrectly?
4. Can the gradient norm warn before a loss monitor reflects an update?
5. How much of the device's theoretical arithmetic is this loop using?
6. How is decimal `0.1` represented in fp32, bf16, and fp8 E4M3?

## Run it

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/tanmays369/training-loop-inspector.git
cd training-loop-inspector
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook training_loop_inspector.ipynb
```

In Jupyter, choose **Kernel → Restart Kernel and Run All Cells**. The notebook selects CUDA first, then Apple MPS, then CPU. Numerical verification runs on CPU float64 where extra precision is useful.

To execute non-interactively:

```bash
jupyter nbconvert \
  --to notebook \
  --execute training_loop_inspector.ipynb \
  --inplace \
  --ExecutePreprocessor.timeout=300
```

## 1. Shapes in a complete step

The example batch has three sequences padded to eight input positions. Sixteen of the 24 positions contain real targets.

- `inputs [B, T] = [3, 8]`: token ID at every padded time position.
- `targets [B, T] = [3, 8]`: expected next-token class.
- `valid_mask [B, T] = [3, 8]`: marks positions that contribute to loss.
- `embeddings [B, T, D] = [3, 8, 24]`: dense vector for each input token.
- `hidden_states [B, T, H] = [3, 8, 32]`: GRU representation at every position.
- `final_hidden [layers, B, H] = [1, 3, 32]`: final state from the single GRU layer.
- `logits [B, T, V] = [3, 8, 32]`: score for each possible next token.
- `loss_sum []`, `valid_tokens []`, and `loss []`: scalar tensors.
- `embedding gradient [V, D] = [32, 24]`: one gradient for each embedding weight.

The code performs all five operations in order: forward pass, scalar loss, backward pass, optimiser update, and gradient reset before the next step.

## 2. One gradient checked two ways

The selected value is `lm_head.weight[4, 2]`. The notebook computes its derivative once with autograd and once by changing the weight by `±1e-5`:

```text
Autograd gradient:     -0.0130584135
Finite-difference:     -0.0130584135
Absolute error:         6.153e-13
Relative error:         4.712e-11
```

Central differences use

```text
[L(w + epsilon) - L(w - epsilon)] / (2 × epsilon)
```

The agreement is an independent check of the backward graph for that parameter. Float64 is used here so the nudge is not lost to fp32 rounding.

## 3. Unequal micro-batches: correct and broken

Each optimiser update accumulates micro-batches containing 12, 8, and 3 valid tokens. The first two follow a `+1` token rule; the short one deliberately conflicts with a `-1` rule.

Correct accumulation gives every token equal weight:

```text
sum of all token losses / total valid tokens
```

The broken method gives every micro-batch equal weight:

```text
mean(micro-batch mean losses)
```

For token counts `[12, 8, 3]` and illustrative mean losses `[2, 2, 5]`, the correct result is `2.391304`; the broken result is `3.000000`, a 25.45% overstatement.

Both training runs start from identical weights and receive identical data. After 35 updates, validation loss is:

- Correct token-weighted accumulation: **0.452402**
- Broken mean-of-means accumulation: **0.867560**

![Correct and broken accumulation curves](artifacts/accumulation_comparison.png)

The bug disappears when micro-batches have equal valid-token counts. That is why fixed-shape tests can miss it.

## 4. Gradient norm as an early warning

The notebook computes the global L2 norm over every parameter gradient before clipping:

```text
sqrt(sum of every squared gradient element)
```

At controlled stress step 12, only the backward signal is multiplied by 30. The raw reported loss is unchanged. The pre-clipping norm jumps **31.1×** to **11.618136**.

Validation loss is sampled at the beginning of each step. It changes by only `-0.002311` at step 12, then by `-0.097943` at step 13 after the stressed update has occurred. The direction is not the point—the delayed visible movement is. The norm identifies the unusual update one observation earlier.

![Gradient norm warning before the next loss observation](artifacts/gradient_norm_lead.png)

This is a controlled demonstration, not a claim that every gradient spike causes divergence. In a real run, the same trace helps decide a clipping threshold from the observed distribution.

## 5. Measured MFU

Model FLOPs Utilisation is estimated as:

```text
MFU = (6 × parameter_count × measured_tokens_per_second)
      / theoretical_peak_FLOPs_per_second
```

The committed run used a 16-core Apple M1 Pro GPU through PyTorch MPS:

- Trainable parameters: **51,808**
- Measured throughput: **20,274 tokens/s**
- Estimated model throughput: **0.006302 TFLOP/s**
- Stated fp32 peak assumption: **5.20 TFLOP/s**
- Estimated MFU: **0.1212%**

This is honestly far from 40%. The model's tiny matrices do not fill the GPU; GRU time steps are sequential; Python and kernel-dispatch overhead dominate; there are no fused kernels or multiple devices; and the `6N` numerator omits framework work still included in elapsed time.

The percentage is only as defensible as its denominator. The notebook labels non-MPS peak values as placeholders so a run on different hardware cannot silently present a false MFU. Replace the peak with the published value for that exact device.

## 6. The bits for decimal 0.1

Decimal `0.1` has a repeating binary expansion:

```text
0.1 = 0.0001100110011…₂ = 1.1001100110011…₂ × 2⁻⁴
```

No finite binary mantissa stores it exactly.

### fp32

The exponent bias is 127: `-4 + 127 = 123 = 01111011₂`. The repeating fraction rounds to 23 bits.

```text
sign | exponent | mantissa
  0  | 01111011 | 10011001100110011001101
bits: 00111101110011001100110011001101
hex:  0x3DCCCCCD
decoded: 0.10000000149011612
```

### bf16

bf16 keeps fp32's eight exponent bits but only seven mantissa bits. Round-to-nearest-even changes the retained tail from `1001100…` to `1001101`.

```text
sign | exponent | mantissa
  0  | 01111011 | 1001101
bits: 0011110111001101
hex:  0x3DCD
decoded: 0.10009765625
```

### fp8 E4M3

The exponent bias is 7: `-4 + 7 = 3 = 0011₂`. Three mantissa bits round `1.100110…₂` to `1.101₂`.

```text
sign | exponent | mantissa
  0  |   0011   | 101
bits: 00011101
hex:  0x1D
decoded: 0.1015625
```

### Precision choice

For a full training run on supported datacenter hardware, **bf16** is the default choice. It retains fp32's exponent range, halves weight/activation bandwidth relative to fp32, and usually avoids fp16 loss scaling. fp8 E4M3 may improve throughput, but only with hardware-aware scaling, selective higher-precision operations, and a convergence comparison against a stable bf16 baseline.

The notebook itself uses fp32 for broad Apple MPS and CPU operation support. That local compatibility choice is separate from the production-training recommendation.

## Reproducibility notes

- Python, NumPy, and PyTorch random seeds are fixed.
- Correct and broken accumulation runs clone the same initial state.
- Plot data is regenerated by the notebook, not hand-authored.
- Assertions stop execution if the gradient check, accumulation comparison, throughput, or bit patterns fail.
- Accelerator timing is synchronized before and after measurement.
- Exact throughput varies with hardware load and software versions; the calculation prints every input needed to audit it.

## Files

- [`training_loop_inspector.ipynb`](training_loop_inspector.ipynb) — executable analysis with retained outputs.
- [`artifacts/accumulation_comparison.png`](artifacts/accumulation_comparison.png) — unequal micro-batch comparison.
- [`artifacts/gradient_norm_lead.png`](artifacts/gradient_norm_lead.png) — gradient norm and validation-loss trace.
- [`requirements.txt`](requirements.txt) — minimal runtime dependencies.

