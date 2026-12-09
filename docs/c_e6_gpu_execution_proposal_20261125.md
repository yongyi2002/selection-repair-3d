# C/E6 borrowed-GPU execution proposal — pending approval

## Current state

This is an execution proposal, not permission to start. The user has paused new chargeable training. Xinyi's separate-account instance is reported as `i-001786deea3d84ea5`, `g5.xlarge`, `us-east-1`; this agent has not connected to it or checked its current state. Borrowing access, a dedicated usage window, and the spending limit still require approval. No messages have been sent to teammates by this agent.

The data-scope decision is complete: the user relayed Xinyi's confirmation that no V3 is approved and full V2 prompts plus simulator v2.1 remain frozen. Both click and text are therefore registered scientifically: 3 arms × 3 seeds × 2 protocols = 18 new PointNet++ trainings, each 4000 steps. Confirmation of data scope does not authorize use of Xinyi's AWS resources.

## Proposed time and cost allowance

- Request at most **2.5 instance-hours total**, including setup, transfer, timing and training. This is a proposed allowance, not a forecast that all 18 runs will finish.
- Request an **incremental spending ceiling of USD 5**, with no larger instance, additional instance, EBS expansion or unapproved retry. Do not describe this operational limit as an AWS-enforced billing cap.
- The coordinator's read-only AWS Pricing API lookup on 2026-11-25 returned **USD 1.006/hour**, Linux On-Demand `g5.xlarge` in `us-east-1`, SKU `79BRGEEZC6TARVWJ`. At that quoted rate, 2.5 instance-hours cost **USD 2.515 for compute**. Recheck the rate and applicable purchasing model before execution; the remaining USD 2.485 is a reserve, not a prediction of all ancillary charges. [AWS EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/).
- Existing EBS storage charges remain separate and continue according to the owner's account state. Record any attributable transfer, IP and S3 costs; use existing available disk rather than expanding it. Confirm with the owner how the borrowing window is charged if the instance was already running.

**GPU completion time is not yet measured.** The local 20-step CPU engineering test is evidence that the code executes; it is not a GPU throughput benchmark or a promise about EC2 runtime. There is no defensible numerical estimate for finishing all 18 GPU runs until the 100-step test below has run on the actual approved host.

After that test, compute the training rate from the slower of the whole 100-step average and its later-half rate. Add measured setup/validation overhead, scaling validation overhead by the number of targets in the other protocol. For each registered run estimate `4000 × seconds_per_step + overhead`; use a 1.5 safety factor plus a 120-second export reserve. Report both the total estimated time for the remaining 18-run list and how many complete runs fit the remaining approved window. If they do not all fit, preserve completed outputs and the unchanged unfinished list; do not shorten training or claim full completion.

## First access must be read-only

After borrowing permission, inspect the existing host before selecting an environment. Record OS/release, architecture, glibc, available Python interpreters, free disk/RAM, existing environments, GPU/driver identity and current GPU processes. Inspect the chosen Python's torch, NumPy and SciPy versions. Do not print credentials or unrelated user files.

Representative inspection commands are `cat /etc/os-release`, `uname -m`, `ldd --version`, `df -h`, `free -h`, `python --version`, and `nvidia-smi`. These are proposed commands only; they have not been run on Xinyi's instance. If someone else's workload is active, do not terminate it or compete for the GPU: obtain the owner's dedicated window first.

The older Ubuntu/PyTorch environment is currently unknown. Do not overwrite its Python environment, upgrade its NVIDIA driver, install a new system CUDA toolkit, run system package upgrades, or assume the `/opt/pytorch` environment from our new-instance bootstrap exists there.

## Isolated environment after approval

Use a new project directory and a dedicated virtual environment, leaving the existing project and environments intact. Prefer a compatible existing Python interpreter; if one is unavailable, report the incompatibility instead of changing system software. Target `torch==2.5.1`, `numpy==1.26.4`, `scipy==1.14.1`, and four CPU threads. Pin and record the Python version and final package list as well.

PyTorch publishes 2.5.1 CPU and CUDA 11.8/12.1/12.4 packages. Choose the CUDA wheel only after verifying compatibility with the installed NVIDIA driver; no choice has been made yet. A CPU wheel is suitable only for an explicitly approved CPU job and cannot be called GPU training. [Official PyTorch 2.5.1 installation options](https://pytorch.org/get-started/previous-versions/#v251).

Set `OMP_NUM_THREADS=4`, `MKL_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=4`. Check `torch.cuda.is_available()` and perform a small CUDA allocation/synchronization before training. A requested CUDA run must fail on CUDA failure; do not silently switch to CPU. Do not use mixed precision, compilation, a different optimizer or altered model settings as an unregistered speed change.

## Data, benchmark and execution sequence

1. Verify the existing payload archive SHA-256 `fe45805a180920457d12a00f4674e4bcf83547c27cbb0df405990636ef38e89e` and every entry in `PAYLOAD_MANIFEST.json`. Apply only the separately audited registration/code update supplied by the coordinator. The 819 MiB archive has not been rebuilt for this update.
2. Confirm that the extracted object folders are exactly 290 training plus 55 validation objects; no test arrays or B model checkpoints are needed for the new trainings. Preserve the original B PCA hash `4cb6a3d6a7aacaf9e517ca3962c02b0c6c1fc7d52cbd25e43296aabaf402a913`.
3. Run a **separate 100-step PointNet++ benchmark** on the actual approved GPU. Use the real 2048-point/batch-4/PCA configuration and include the full admitted validation pass. Save its output as a timing artifact. Never resume this benchmark as a 4000-step model.
4. Inspect measured time, memory, finite loss, CUDA identity and data audits; compute the remaining-run budget before admitting a full run. Continue only within the approved financial and resource-usage bounds.
5. Execute registered runs from fresh seeds. Keep original B configurations except the registered backbone/device/output/data-location changes. Retain checkpoints, probabilities, thresholds, source/sampling audits, full logs, and unfinished run IDs.

The local plan-only artifact is `outputs/c_e6_click_text_registration_20261125/plan.json` (one timing run plus 18 full runs); its `execution_hold.json` records the current pause. The existing runner canonicalizes a combined protocol selection as text then click within each seed. For a click-first borrowing window, use two explicitly registered per-protocol jobs; do not select run order using observed performance.

## Shared-host safety and end of window

Do **not** run the existing new-instance bootstrap unchanged on a borrowed host. It contains whole-instance shutdown behavior intended for a disposable instance created for this project. On Xinyi's instance, use job/process timeouts and terminate only our own process group. Do not invoke `shutdown`, EC2 stop/terminate, or change lifecycle settings unless the owner explicitly authorizes those actions for the agreed window.

Export results and logs before returning the host. Record actual usage and outstanding runs. Preserve the owner's original environment and files. Any extension of the time/spend window or change to the instance requires a separate explicit decision; elapsed time or an unanswered request is not approval.
