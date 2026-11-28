# RAM planning and measured setups

## Simple RAM planning targets

Use the following round capacities to plan a setup by encoder, dataset, and
model configuration. These are **recommended starting budgets, not verified
minimum requirements**. They do not depend on a particular processor brand or
machine model. GB in this table means `10**9` bytes.

| Workflow | Configuration | Recommended RAM budget |
| --- | --- | ---: |
| Tiny complete verification | 32 synthetic items, MiniLM, smoke configs | **4 GB** |
| MiniLM + RQ-VAE tokenizer | Beauty or ML1M, including feature preprocessing | **8 GB** |
| MiniLM + RQ-VAE tokenizer | Full ML32M, including feature preprocessing | **32 GB** |
| Default sentence-T5-XXL + RQ-VAE tokenizer | Beauty or ML1M, including feature preprocessing | **32 GB** |
| Default sentence-T5-XXL + RQ-VAE tokenizer | Full ML32M, including feature preprocessing | **64 GB** |
| Small Beauty retriever | 1 layer, width 64, batch 32, 2 beams; cached features | **8 GB** |
| Standard Beauty retriever, smaller batch | 4 layers, width 384, batch 64, 10 beams; cached features | **8 GB** |
| Standard Beauty retriever, full batch | 4 layers, width 384, batch 640, 10 beams; cached features | **32 GB** |

Assumptions: one process, the repository's data/history sizes, and ordinary
FP32 model storage without offloading. The text encoder is used for inference,
not fine-tuned. MiniLM encoding uses batch 32; XXL uses batch 2. Retriever rows
assume the tokenizer checkpoint and matching processed features already exist.
For an end-to-end workflow, plan for the largest budget among its stages;
the tokenizer and retriever train separately.

The budgets round up to capacity tiers with room for the OS, framework, data,
and temporary allocations. MiniLM and retriever budgets are estimates informed
by the short profiles below; not every row was measured on CPU or at the listed
capacity. XXL budgets additionally use the weight-storage estimate below and
are not validated by a complete default-encoder run. They are planning estimates
from this project, not vendor specifications or guaranteed hardware minima.

Actual peaks still vary with runtime and implementation. A separate GPU also
needs sufficient VRAM; these system-RAM budgets are not VRAM requirements or
a guarantee of GPU compatibility. Larger batches, histories, models, catalogs,
or concurrent jobs require reassessment. **Model download size is not a RAM
requirement.** The original XXL setup failed on the reviewer's 8 GB machine.
For the distinction between weights, optimizer state, activations, and temporary
buffers, see Hugging Face's [model memory anatomy](https://huggingface.co/docs/transformers/v4.37.0/en/model_memory_anatomy).

## Measured profiles

Measured on **Apple M4 Pro, 48 GiB physical unified memory**, using the `rqvae`
conda environment (Python 3.10.19, PyTorch 2.10.0). All rows use pinned MiniLM
features (384 dimensions) and two training steps with evaluation/checkpointing.
CPU compilation is disabled; native MPS compilation is enabled. These are
observations on this machine, **not tested minimum system capacities**.

Fresh means processed features were rebuilt, with source data and model
downloads already cached. Warm means processed features already existed and
the sentence encoder was not loaded. Memory values are **GiB** (`2**30` bytes).

| Workload | Feature cache | Training batch | Peak process RSS | Sampled MPS tensors | Sampled MPS driver |
| --- | --- | ---: | ---: | ---: | ---: |
| Tiny CPU verification, 32 synthetic items; largest of the two stage peaks | Fresh tokenizer / warm retriever | 8 / 4 | 0.59 | N/A | N/A |
| CPU Beauty preprocessing and tokenizer, 12,101 items | Fresh | 640 | 2.98 | N/A | N/A |
| CPU Beauty small retriever, full ranking evaluation | Warm | 32 | 1.20 | N/A | N/A |
| MPS Beauty tokenizer, 12,101 items | Warm | 640 | 1.04 | 0.49 | 1.81 |
| MPS Beauty original-size retriever, full ranking evaluation | Warm | 640 | 1.43 | 7.50 | 15.54 |
| Same MPS retriever and beam count, smaller batch | Warm | 64 | 1.50 | 1.33 | 2.35 |
| MPS ML1M tokenizer, 3,416 filtered items | Warm | 64 | 0.95 | 0.06 | 1.12 |
| MPS ML32M preprocessing and tokenizer, 87,585 items | Fresh | 64 | 13.46 | 1.41 | 50.38* |

The small CPU retriever uses `d_model=64`, `d_ff=128`, one layer and two beams.
The original-size retriever uses `d_model=384`, `d_ff=1024`, four layers and
ten beams. Their memory figures describe different architectures; they are
not interchangeable benchmark configurations.

*The ML32M driver accounting counter exceeded the machine's 48 GiB physical
memory during this successful run. It is retained as an observed counter, not
interpreted as resident memory or a 50 GiB hardware minimum.*

RSS is the process's resident-memory high-water mark. MPS tensor memory counts
live tensors and excludes allocator caches; MPS driver memory also includes
allocator pools and MPS/MPSGraph allocations. See the PyTorch definitions for
[tensor allocations](https://docs.pytorch.org/docs/2.10/generated/torch.mps.current_allocated_memory.html)
and [driver allocations](https://docs.pytorch.org/docs/2.10/generated/torch.mps.driver_allocated_memory.html).
The MPS peaks are sampled every 0.1 seconds and can miss short-lived peaks.
These counters are potentially overlapping views of unified memory: **do not
sum the columns into an exact RAM requirement**. RSS also excludes child
processes and other applications. Leave room for the OS, compilation processes,
and other workloads; assess whole-system memory pressure on your own machine.

Raw byte counts, package versions, exact configurations, and measurement scope
are preserved in [memory-profiles.json](memory-profiles.json). The model-code
commit is recorded there; the profiler and configurations are included in this
revision. These short profiles do not establish a long-run maximum or training
convergence.

## Default XXL encoder and unmeasured setups

| Setup | What is established | What remains unknown |
| --- | --- | --- |
| Default XXL preprocessing on an 8 GB CPU machine | Reviewer reproduced an out-of-memory kill; do not use this setup | No successful full run at this capacity |
| Default XXL on this 48 GiB MPS machine | Model loaded and encoding began | Complete cold-cache preprocessing peak; the projected 1.5-2 hour pass was stopped |
| CUDA GPU | No CUDA device was used for these measurements | Verified host-RAM and VRAM minima for any GPU configuration |
| Mixed precision, multiple devices, or other machine capacities | Not profiled | Capacity and scaling; do not extrapolate the MPS table into CUDA VRAM requirements |

The [reviewer's finding](https://github.com/EdoardoBotta/RQ-VAE-Recommender/issues/72)
concerns loading the text encoder before training. Reducing only the encoder
batch size cannot shrink its resident weights.

Inspection of the pinned XXL checkpoint header found **4,864,791,552 FP16
tensor elements** in its main `model.safetensors`, a **9.73 GB** serialized file
(about 9.06 GiB). If those tensors are materialized as FP32, their storage alone
is **19.46 GB / 18.12 GiB**. This is a **weight-only arithmetic estimate**, not
a measured runtime peak or a statement of the loader's selected runtime dtype.
It excludes additional modules, tokenization, activations, dataset processing,
and framework overhead. MiniLM's roughly 91 MB weight file likewise does not
represent its complete process-memory cost.

## Choosing a starting configuration

For a constrained machine, start with the tiny CPU workflow:

```bash
python scripts/review_smoke.py
```

For a check on real Beauty data, run the following from an activated environment
(for example, `conda activate rqvae`) in a macOS/Linux shell:

```bash
ACCELERATE_USE_CPU=true TORCHDYNAMO_DISABLE=1 rqvae-train configs/rqvae_amazon_cpu_check.gin
ACCELERATE_USE_CPU=true TORCHDYNAMO_DISABLE=1 rqvae-train-decoder configs/decoder_amazon_cpu_check.gin
```

These checked-in configurations use MiniLM and two training steps, save the
tokenizer checkpoint for stage two, and run ranking evaluation with the small
CPU retriever. They require the real P5 source download on first use; logging is
disabled. Both exact commands passed in `rqvae`. This is a low-memory starting
point, not a guarantee that every 8 GB system will fit: the measurements above
were collected on a 48 GiB machine. Increase iterations only after the checks
complete; the two-step ranking values are not benchmark-quality claims.

For PowerShell, set `$env:ACCELERATE_USE_CPU="true"` and
`$env:TORCHDYNAMO_DISABLE="1"`, then run the two training commands without the
shell-style variable prefixes. Windows execution was not remeasured here.

Useful configuration controls:

- `train.item_text_encoder` and `train.item_text_batch_size` affect preprocessing.
  Changing the encoder requires a matching feature cache and a newly trained
  tokenizer, even if output dimensions match. An old checkpoint is not made
  compatible by changing `train.vae_input_dim` alone.
- `train.batch_size` and `train.top_k_for_generation` affect retrieval memory.
  The batch-640 versus batch-64 rows keep the same model and ten beams, showing
  the measured benefit without assuming linear scaling.
- `train.t5_d_model`, `train.t5_d_ff`, and `train.t5_num_layers` change model
  capacity and memory; checkpoints must match those architecture choices.
- Tokenizer K-means initialization can use up to **20,000 items independently
  of the training batch size**. Lowering `train.batch_size` does not remove
  that initialization peak. Large ratings-table preprocessing can also dominate
  host RAM, as the ML32M row demonstrates.

## Measuring another setup

The profiler executes the same training module/configuration interface and
writes a JSON report, including a report on failure. For example:

```bash
ACCELERATE_USE_CPU=true TORCHDYNAMO_DISABLE=1 python scripts/profile_memory.py \
  --output out/memory/cpu-check.json train_rqvae configs/rqvae_amazon_cpu_check.gin

python scripts/profile_memory.py --mps --output out/memory/mps.json \
  train_decoder configs/decoder_amazon.gin
```

The second command profiles the supplied full configuration; select an explicit
short-run configuration if you only want a memory check. On POSIX, RSS uses the
OS high-water mark; on Windows it is sampled using psutil. `--mps` must be
requested explicitly on an available MPS device. The tool measures one process,
not aggregate multi-device/worker memory. It does not collect CUDA VRAM counters
or inspect container memory limits. psutil is installed with the project's
Accelerate dependency.

Record whether processed features already exist. To measure rebuilding them,
set `train.force_dataset_process=True` in the selected configuration. Keep the
configuration, source revision, and environment alongside each report.
