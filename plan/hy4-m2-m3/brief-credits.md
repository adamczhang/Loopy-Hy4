# Brief: credits research (Opus) — AMD credit sign-up steps and other compute credit deals

Outputs: `plan/hy4-m2-m3/out/cloud-credits/REPORT.md`. Research only: **no sign-ups, no forms submitted, no accounts
created, and never send the owner's name, email or any personal detail to any site.** Web search and page reads only.

## Context
We will rent GPU time for a training job: a 150-step pilot ($26-40 at DigitalOcean's MI300X price, $2.59/h), then a
full run ($50-200), budget $350 total, every rental approved by the owner. The job needs **one GPU with ≥141 GB, ideally
an MI300X 192 GB** (ROCm, PyTorch + Triton; our trainer is built and tested on ROCm). Fallback: H200 141 GB (CUDA; the
trainer's Triton kernels would need a check there). Windows: pilot within ~1 week, full run within ~2-4 weeks. The
owner is an individual hobbyist/researcher in the US (no company, no startup), wants the project to learn the stack.
M0 research (2026-12-02) found: AMD Developer Cloud $100 free credit by application, 30-day expiry
(https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html); DigitalOcean MI300X $2.59/h;
Hot Aisle MI300X $2.99/h; RunPod H200 $3.59/h; flat-fee plans offer no ≥100 GB GPU.

## Task
1. **AMD Developer Cloud credit, exactly:** current terms (amount, expiry, eligibility, which GPUs/regions, whether the
   credit runs MI300X droplets and for how many hours, any limits on use), the application URL and every field the
   form asks for (so the owner can fill it in one go), whether an AMD account is needed first, typical approval time,
   and how the credit is redeemed (it runs on DigitalOcean infrastructure? separate console?). Our application text is
   at `out/cloud-credits/amd-credit-application.md`; say if it fits the form's limits.
2. **Other credit deals** an individual in the US can get **now** for ≥141 GB GPUs (or MI300X): cloud sign-up credits
   (check whether GPU droplets/instances are excluded), research/academic or open-source compute grants, AMD or partner
   programs (e.g. AMD AI Developer Program, ROCm-related offers, TensorWave, Hot Aisle, Vultr, Crusoe, Nebius, Lambda,
   RunPod, Vast.ai, Hyperbolic, Prime Intellect, DigitalOcean promos, Modal, Lightning, Google/AWS/Azure programs).
   For each: amount, hardware, eligibility (individual OK?), expiry, effort to apply, approval time, fit for us,
   source URL and the date you read it. Prices and terms change — cite each.
3. **Recommendation:** which to apply for now (ranked by expected $ for our job ÷ effort), in what order relative to
   the 30-day expiries (pilot ~1 week out, full run 2-4 weeks), and what the owner has to do for each (minutes, what
   info, any card or KYC).

Report: REPORT.md (table + steps) and the 10-line format.
