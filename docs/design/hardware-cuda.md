# Hardware & CUDA Integration

## Local execution

The training CLI already supports CUDA through PyTorch device selection:

- `training.py` picks `cuda` automatically when `torch.cuda.is_available()` is true, otherwise falls back to CPU (`--device` overrides).
- CUDA is used for all tensor operations via PyTorch — matrix multiplications in the LSTM/linear layers run on the GPU with no custom kernels required.
- Gradients are clipped (`clip_grad_norm_`, max norm 1.0) before each optimizer step, which matters for stable training on GPU.
- The Docker image is CPU-compatible only; it is a convenience for reproducible runs, not the performance path.

The crypto/Kalshi experiment (`crypto_model_pytorch.py`) uses the same pattern — `cuda` if available, else `cpu`.

## Cloud infrastructure proposal (DigitalOcean)

**Status:** proposal, not yet deployed. Server acquisition is the immediate project priority.

### Architecture

1. **Control / data server** — a low-cost CPU Droplet running continuously. Responsibilities: collect financial data, prepare datasets, manage training configurations, coordinate GPU sessions, and host the prediction log.
2. **On-demand GPU server** — an NVIDIA RTX 4000 Ada GPU Droplet provisioned only when a training experiment runs; destroyed afterwards to minimise cost.
3. **Shared storage** — DigitalOcean Spaces for persistent datasets, model weights, checkpoints, and experiment logs.

### Questions the testing phase must answer

- Can the candidate architectures train effectively on cloud GPU resources?
- What are the actual compute/memory requirements (GPU utilisation, CPU, RAM)?
- How long does a typical training session take?
- How does performance vary across datasets, hyperparameters, and architectures?
- What is the real cost per training session and per month of experiments?
- Is on-demand provisioning reliable enough (provision → train → destroy automation)?
- Would this scale to a permanent deployment?

### Estimated cost

- Baseline estimate: **~$24.41/month**, assuming ~13 GPU sessions/month × ~45 minutes each.
- Recommended conservative budget: **~$27–30/month** to absorb variation in session length.
- This is an experimental budget, not a production operating cost.

### Scope limits

The proposal covers research and testing only — not live trading, continuous inference, or production availability. Future considerations (larger GPU, automated retraining, model serving, monitoring) are explicitly out of scope until experiment results justify them.

### Evaluation areas during testing

| Area | What is measured |
| --- | --- |
| Computational requirements | GPU utilisation, CPU usage, memory consumption |
| Training performance | Time per session/epoch |
| Model performance | Train/validation loss, out-of-sample metrics |
| Infrastructure cost | Actual spend per session |
| Automation | Reliability of GPU provision/destroy cycle |
| Scalability | Headroom for larger datasets and models |

## Practical notes

- Training data volumes are small (hundreds of sequences at current scale), so a single mid-range GPU is sufficient; the GPU mainly buys faster epoch turnaround for sweeps, not capacity.
- The dominant cost risk is leaving GPU droplets running idle — provisioning must be paired with automatic destruction or strict manual teardown.
- CPU training remains viable for the smallest models and should be benchmarked as a cost baseline before assuming GPU is required.
