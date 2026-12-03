# Flat-fee, subscription and free GPU options (read 2026-12-02)

**Bottom line:** no flat-fee plan gives one GPU with 100-150 GB of memory. The best plans stop at 80 GB (A100 80 GB)
or 96 GB (RTX PRO 6000). The useful free money is the **AMD Developer Cloud $100 credit**, which runs on 1x MI300X
with 192 GB. Lightning's free tier is good for the small-model learning stage, not for Hy4.

| Option | Cost | GPUs and memory | What it buys a month | Holds ~100-150 GB on one GPU? | Source |
|---|---|---|---|---|---|
| **Google Colab Pro / Pro+** | Prices and the units table need a login; not readable | The FAQ says GPU types "vary over time" and are "subject to availability". A secondary source lists T4, L4, A100 40 GB and A100 80 GB for Pro+, with no H100 | Secondary sources only: Pro 100 units/month, Pro+ 500 (one 2026 guide says 600); about $0.10 a unit; A100 80 GB about 7.5 units/h, so **about 13 A100-80GB hours a month on Pro, 67 on Pro+** (estimate from unverified rates); H100 rate not found. Pro+ runs up to 24 h; free tier up to 12 h | **No** (80 GB at most) | https://colab.research.google.com/signup (login wall); https://research.google.com/colaboratory/faq.html; units: https://mccormickml.com/2024/04/23/colab-gpus-features-and-pricing/ (secondary, updated 2026-03) |
| **Kaggle** | Free | The docs page is JavaScript-rendered and was not readable. Secondary sources say P100 16 GB or 2x T4 16 GB | Secondary: about 30 GPU-hours a week, 12-hour sessions, phone verification required | **No** (16 GB) | https://www.kaggle.com/docs/notebooks (not rendered); secondary search results |
| **Lightning AI** | Free tier $0; Pro listed as both $50/mo and $20/mo (page unclear); Teams $140/mo | T4, L4, L40S, A100, H100, **H200 141 GB** ($4.50/h), RTX PRO 6000, B200 | Free: "up to 30 credits", "~50 GPU hours on interruptible machines" (cheap GPUs), 4-hour sessions on A100/H100/H200, 2 GPUs at once | **H200 is offered, but billed hourly from credits**: 30 credits is about 6.7 H200-hours at $4.50 (estimate, if 1 credit = $1, which the page does not state) | https://lightning.ai/pricing |
| **Paperspace / DigitalOcean Gradient** | Free / Pro $8 or $12 (page shows both) / Growth $39 a month | Paperspace notebooks: H100 80 GB at $3.09-5.95/h (page conflicts); **no H200 or MI300X** | No free GPU hours; 12-hour auto-shutdown on Free | **No** on Paperspace. DigitalOcean GPU Droplets (not flat-fee) have H200 $4.47 and MI300X $2.59 a GPU-hour | https://www.paperspace.com/pricing ; https://www.digitalocean.com/pricing/gpu-droplets |
| **Modal** | Starter $0 + usage; Team $250/mo | H200, B200, H100, A100, RTX PRO 6000, L40S | **$30/month free credit** on Starter, about 6 H200-hours (30 / 4.99). Team includes $100/mo. Academics "up to $10k" (application) | Yes (H200), by the hour | https://modal.com/pricing ; https://modal.com/academics ; https://modal.com/startups |
| **AMD Developer Cloud** | **$100 complimentary credit** for AMD AI Developer Program members ("qualified developers who apply"); expires **30 days** after deposit | **1x MI300X 192 GB**, 20 vCPU, 240 GB RAM, 720 GB boot + 5 TB scratch NVMe (or 8x) | About **38 MI300X-hours** if billed at DigitalOcean's $2.59/h (the dev cloud's own rate is not on the page) | **Yes** (192 GB) | https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html |
| **Vast.ai sponsorship** | Grant, terms not public | H200 | alesha-pro got "a `$500` H200 compute grant" from Vast.ai for Looped-Qwen3.8-Flash-Next. Vast's "Startup Program" link has no terms | Yes | https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next (README line 191); https://vast.ai/pricing |
| **Hugging Face community GPU grants** | Grant for "an innovative Space" (applied for in Space settings) | Spaces hardware up to RTX PRO 6000 96 GB ($2.75/h) or 8x A100 ($20/h); H100 "removed December 2025" | For hosting Spaces, not training jobs | Not on one GPU (96 GB at most) | https://huggingface.co/docs/hub/spaces-gpus |
| Hyperbolic / DigitalOcean / Prime Intellect | $1 phone credit + $5 deposit / $5 generic credit / none found | | | | https://app.hyperbolic.ai/gpus ; DO page above |

**Which flat-fee option fits which stage (my judgment):**
- **Learning the trainer on a small model:** use the local 4x R9700 first (free). Lightning Free (about 50 GPU-hours
  on interruptible machines) or Kaggle (about 30 h a week) can serve as a CUDA cross-check if the trainer needs CUDA.
  Colab Pro ($10-ish a month, price not confirmed) is not needed.
- **Hy4 pilot:** no flat-fee plan works. The **AMD Developer Cloud $100 credit** is worth applying for: it is 1x
  MI300X with 192 GB, enough memory, and it needs a sign-up, so it is the owner's call. It expires in 30 days, so
  apply only once the trainer is ready. Modal's $30 a month is a small top-up.

## openai-credits

The question: can the owner's roughly 20,000 ChatGPT/Codex plan credits (not API credits) pay for any GPU work?

**Answer: no.** These credits buy model usage in ChatGPT and Codex. They give no GPU access, cannot be converted to
API or fine-tuning credit, and OpenAI fine-tuning cannot train an adapter for Hy4-flash. All pages were read on
2026-12-02.

1. **What the credits buy.** "Credits let you continue using eligible features after reaching your plan's included
   limits." The current list is "Codex, ChatGPT Work, Word, Excel, and PowerPoint". Codex uses credits per 1M tokens
   (GPT-6.2 Sol: 50 input / 250 output), and "a typical ... task may use 2-15 credits". Credits expire 12 months after
   purchase and cannot be transferred. They "are not API credits".
   https://help.openai.com/en/articles/12642688 ; https://learn.chatgpt.com/docs/pricing
2. **GPU access: none.** Codex cloud runs tasks on "OpenAI-managed computers" with a `universal` image. Internet is
   off by default and no hardware is documented; "standard Codex Cloud environments have no separate VM charge".
   A third-party write-up gives 2-4 vCPU and 8-16 GiB RAM, with no GPU (not on an OpenAI page, unverified). No OpenAI
   product found lets a user run their own PyTorch training on a GPU.
   https://learn.chatgpt.com/docs/environments/cloud-environment ; https://help.openai.com/en/articles/20001545-using-codex-cloud ;
   https://help.openai.com/en/articles/11369540-codex-rate-card ; https://capitalandcompute.net/blog/how-codex-cloud-environments-work/
3. **Fine-tuning: does not apply.** Only OpenAI's own models can be fine-tuned (gpt-4.1 and gpt-4.1-mini for SFT and
   DPO, gpt-4o for vision). New training jobs are possible only "until December 15, 2026". No page offers to
   download fine-tuned weights. For gpt-oss, "We do not offer fine-tuning through OpenAI APIs for these models".
   **Confirmed: OpenAI fine-tuning cannot train an adapter for an open-weight model such as Hy4-flash.**
   https://developers.openai.com/api/docs/guides/model-optimization ; https://help.openai.com/en/articles/11870455

**What the credits can do here:** pay for Codex desk work, which is free compute in GPU terms. That covers porting the
loopedqwen trainer to Hy4's modules, data-prep scripts, dry-run harnesses and reviews. It saves agent time, not GPU
dollars.
