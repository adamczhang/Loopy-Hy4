# Free and discounted compute we could use

Public pages only, read **2026-12-02**. Nothing was applied for. The full evidence is in `notes/credits-signup.md` (new-account
and referral offers) and `notes/credits-grants.md` (grants, programs, subscriptions). Several AMD pages timed out, so some
AMD terms come from search-engine extracts of AMD's own pages; those are marked *(snippet)*.
**[co]** = companies only. **[stu]** = students or academics only. "nf" = not found.

## A. Routes that can pay for one MI300X or H200

| Route | Amount | Eligibility | How to get it | Approval | Expiry | Covers 1x MI300X / H200 | Card needed | Source |
|---|---|---|---|---|---|---|---|---|
| **AMD AI Developer Program → AMD Developer Cloud credit** | **$100**, "roughly equivalent to 50 hours". One 2026 AMD article says $50; check the confirmation email | Free program, open to individuals; "subject to program terms and provider review". New ADC/DO account | Join the program → My Benefits → Free Cloud Credit form → activate the cloud account from the email | About **3 business days** *(snippet / 3rd-party)* | **30 days** after deposit or activation (sources differ) | **Yes, 1x MI300X 192 GB only.** At DO's $2.59/h that is 38.6 h; at the $1.99/h a 3rd-party saw in the console, 50 h | **Yes** (payment method on file) | https://developer.amd.com/cloud-credit/ ; https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html |
| AMD Developer Cloud **additional credit** | nf | Members who have used the first credit; the cloud is "intended for independent developers and open-source project contributors" | Form: how the first credit was used, the plan, project links | nf | nf | Yes (same cloud) | Yes | https://developer.amd.com/cloud-credit/ |
| CloudRift AI Grant | **$100-$1,000** | "Anyone building something real", hobbyists included | Short online form | Reviewed every 2 weeks (2nd and 4th Tuesday) | nf | **Not MI300X or H200 on demand** (H100/H200 are reserved-only). It has **on-demand MI350X**, which has more memory than an MI300X (288 GB per AMD's spec, not checked on CloudRift) and is a different chip (CDNA4). Its API and caps were not checked | nf | https://cloudrift.ai/ai-grant |
| Vast.ai grant (alesha-pro precedent) | $500 H200 in that one case | No public program or form | Direct pitch to Vast, citing the precedent and the open MIT release | nf | nf | H200 | nf | https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next |
| Modal Starter | **$30/month**, recurring, no rollover *(3rd-party)* | "Small teams and independent developers" | Automatic | Instant | Resets monthly | **H200 yes** ($4.99/h, about 6 h a month). Each run is limited to 24 h, no SSH VM | Payment method needed to run GPUs | https://modal.com/pricing ; https://modal.com/docs/guide/budgets |
| Lightning AI Free | **Up to 30 credits, 1 credit = $1** (5 at sign-up + 25 for adding a card), one-time | Individuals; **phone number required** | Automatic | Instant | 12 months | H200 listed ($4.50/h) → about 6.7 h. **4-hour session limit** on Free | 25 of the 30 credits need a card | https://lightning.ai/pricing ; lightning.ai/docs/platform/overview/faq/billing.md |
| RunPod referral (for the new user) | Random **$5-$500**; "most will receive $5, about 96% $10 or less" (EU: fixed $5) | New user signed up via **Google SSO** after 2025-06-15 who loads ≥ $10; needs someone's referral link | Referral link | After the $10 load | nf | Balance; H200 Community $3.59 | Load $10 | https://docs.runpod.io/accounts-billing/referrals |
| Hyperbolic referral | **$6** to the new user | New user who tops up ≥ $5 within 14 days | Referral link | On top-up | nf | H200 1x (hour-to-hour stock) | Yes ($5 minimum) | https://hyperbolic.ai/blog/referral-program |
| Lambda Research Grant | "Up to $5,000 in cloud credits" | "Qualifying researchers"; a 3rd-party says academic affiliation is needed (probably **[stu]**) | Typeform on the page | nf | nf | **Lambda lists no 1x H200 or MI300X** | Card + phone *(3rd-party)* | https://lambda.com/research |
| Prime Intellect RL Residency | nf (compute grants) | "Limited number of residents"; RL environments and evals. Individuals are not excluded; poor topic fit | Typeform | nf | nf | H200 $5.48 on Prime | nf | https://www.primeintellect.ai/blog/rl-residency-retrospective |
| inference.net grants | "Up to $10,000 in free compute" | "Developers and researchers working on open-source AI projects" | Form (project, GitHub) | Rolling | nf | **nf, may be inference only** | nf | https://inference.net/grants/ |
| AMD Instinct GPU Evaluation Program (Hot Aisle, TensorWave, Vultr, Crusoe…) | "Varies by partner" | Academic/non-profit track; the FAQ also names start-ups and companies. Weak fit for an individual | Partner form on amd.com | "Within two weeks" | Varies | MI300X-class | nf | https://www.amd.com/en/developer/resources/cloud-access.html |
| TensorWave MI300X trial (AMD form) | "Free 72 hour" trial | nf; "allocation will be determined by TensorWave" | AMD form | nf | 72 h | MI300X, **GPU count nf**, no self-serve API (sales-led) | nf | https://www.amd.com/en/forms/sign-up/mi-300x-trial-on-tensorwave.html |

## B. Checked and not usable

| Route | Why not | Source |
|---|---|---|
| Google Cloud $300 / 90 days | The free trial cannot add GPUs. H200 exists only as `a3-ultragpu-8g` (8 GPUs); 1x H100 is 80 GB | docs.cloud.google.com/free/docs/free-cloud-features |
| Azure $200 / 30 days | ND MI300X v5 and ND H200 v5 are 8-GPU only; free subscriptions cannot get quota increases | azure.microsoft.com/en-us/free/ |
| AWS $100 + up to $100 (Free plan) | H200 = p5e/p5en.48xlarge, 8 GPUs; the 1x p5.4xlarge is an 80 GB H100 | aws.amazon.com/free/faqs/ |
| Oracle OCI $300 / 30 days | H200 = BM.GPU.H200.8 (8 GPUs); new tenancies start with a GPU limit of 0 | docs.oracle.com/iaas/Content/FreeTier/freetier.htm |
| DigitalOcean new-account credit | Amount unclear: old $200/60-day pages redirect; the pricing FAQ example says $5/90 days. **No page says it covers GPU Droplets** | digitalocean.com/pricing |
| DigitalOcean Hatch **[co]** | Core credits exclude GPU Droplets | digitalocean.com/startups |
| Vultr trial | No amount in its own docs ($250-300 only on 3rd-party pages); no 1x MI300X or H200 plan in the public API | docs.vultr.com/platform/create-an-account |
| Nebius | Free trial **suspended 2026-07-13**. Builder Program up to $50 ($25 + $25, verification); H200 coverage nf. Research grants **[stu]** | docs.nebius.com/signup-billing/free-trial ; nebius.com/nebius-research-grants |
| Vast.ai referral / Startup Program **[co]** / EDU **[stu]** | The referred user gets nothing; the startup program matches verified spend ("No upfront giveaways") | docs.vast.ai/guides/reference/referral-program ; vast.ai/startup |
| Thunder Compute | $20 for US students **[stu]**; no H200 or MI300X | thundercompute.com/students |
| Modal for Startups **[co]**; Modal academics **[stu]** | "We do not grant credits to personal workspaces" | modal.com/startups |
| Together research credits **[stu]**, invite-only | | together.ai/research-credits-program-request |
| NVIDIA Inception **[co]**; NVIDIA Brev | Inception needs a company; Brev credits are bought, not free | nvidia.com/en-us/startups/ |
| Microsoft for Startups **[co]**; Claude for Startups **[co]** | Need a company (Claude: funded, under 4 years) | learn.microsoft.com/en-us/startups ; claude.com/programs/startups |
| Hugging Face community GPU grant; HF PRO | Spaces (demos) only, 80 GB A100 at most; PRO gives $2/month of inference | huggingface.co/docs/hub/spaces-gpus ; huggingface.co/pricing |
| Google TPU Research Cloud | Free TPUs, open to anyone, but TPU v5p has 95 GiB a chip, so the 287 GB FP8 model needs 4+ chips plus a JAX/torch-xla port of the trainer. Impractical | sites.research.google/trc/faq/ |
| Crusoe | GB200 programs only (discretionary) | crusoe.ai/build |
| Hot Aisle, Shadeform, Prime Intellect, TensorWave (self-serve) | No sign-up credit found | see notes |
| Hackathons Dec 2026 - Feb 2027 with GPU credits | None found | developer.amd.com/events |

## C. The owner's subscriptions

- **Claude (Max):** $100/month (Max 5x) or $200/month (Max 20x) of **Claude API credit** after linking a Console org. No
  GPU or cloud partner credit found. https://support.claude.com/en/articles/17154008
- **ChatGPT/Codex:** plan credits buy no GPU (pricer, read this morning). ChatGPT **Pro and Business** carry an API credit benefit
  equal to the tier price ($100/$200/$500 a month; Plus excluded). It is OpenAI API only: no GPU, and fine-tuning covers
  only OpenAI models. https://help.openai.com/en/articles/20001626
- Neither carries compute or partner credits usable for this rental. Both pay for desk work only.

## D. What is realistically obtainable

| | Amount | Odds | Fits the pilot? |
|---|---|---|---|
| AMD Developer Cloud first credit | **$100 (38-50 MI300X-hours)** | High (an open program with a simple form) | **Yes**: covers the pilot (4.5-15 h) about 3 times over |
| AMD additional credit (after the first is used) | nf | Moderate (the project fits "open-source contributors") | Yes, for the 20-60 h full run |
| Vast.ai direct pitch | ~$500 precedent | Low-moderate; needs a public project to show | H200 fallback / full run |
| CloudRift grant | $100-1,000 | Moderate for a small amount | Only if MI350X works (the same ROCm stack, but a new chip) |
| Modal $30/month, Lightning $30 once, RunPod/Hyperbolic referral $5-10 | ~$65-75, all H200 | Certain, but small | Awkward: Modal caps each run at 24 h with no SSH; Lightning caps sessions at 4 h. A CUDA cross-check at most |

**Realistic total for this project: $100 for certain** (AMD, MI300X), **plausibly $200-600** if the AMD follow-up credit or
the Vast pitch comes through, plus about $65 of small H200 top-ups that suit cross-checks, not the pilot.
