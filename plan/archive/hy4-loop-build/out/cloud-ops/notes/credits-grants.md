# Compute credits and grants for one >=141 GB GPU (individual, open-source, MIT)

Read 2026-12-02. Desk research only (public pages, no sign-ups). Every amount below is from the URL
next to it. "not found" means the page did not state it (or I could not load it). "[3rd-party]"
marks sources that are not the program's own page. Need: 1x MI300X 192 GB (preferred) or 1x H200
141 GB for 10-60 h, for an MIT-licensed looped adapter for Tencent Hy4-flash, published on HF.

## Summary table

| Program | Amount | Eligibility | How to apply | Approval time | Expiry | Covers 1x MI300X / H200? | Card? | URL |
|---|---|---|---|---|---|---|---|---|
| AMD AI Developer Program -> AMD Developer Cloud intro credit | $100 ("roughly equivalent to 50 hours") | Program members; free, open to anyone; "subject to program terms and provider review" | Join program, My Benefits -> Free Cloud Credit form, activate cloud account from email | "three-business-day turnaround" (form confirmation, [3rd-party]); older AMD pages: 2-3 business days | 30 days after activation | Yes, MI300X (1x price $2.59/h on DO docs; $1.99/h per [3rd-party]) | Yes (payment method required) | https://developer.amd.com/cloud-credit/ |
| AMD Developer Cloud additional credit | Amount not stated | Members who have used the intro credit | Form via account.amd.com: how first credit was used + plan + project links | not found | not found | Yes (same cloud) | Yes | https://developer.amd.com/cloud-credit/ |
| AMD Instinct GPU Evaluation Program (partners: Hot Aisle, TensorWave, Vultr, Crusoe, ...) | "varies by partner"; academic track "up to 1 year (based on proposal)" | Mixed: academic/non-profit research track; FAQ also says start-ups and companies | Partner request form on amd.com | "within two weeks" (FAQ) | varies | MI300X-class, partner-dependent | not found | https://www.amd.com/en/developer/resources/cloud-access.html |
| TensorWave MI300X trial (AMD form) | "free 72 hour" MI300X trial | not confirmed (page timed out) | AMD sign-up form; "Allocation will be determined by Tensorwave" | not found | 72 h | MI300X (count not found) | not found | https://www.amd.com/en/forms/sign-up/mi-300x-trial-on-tensorwave.html |
| Vast.ai (alesha-pro precedent) | $500 H200 grant (one case) | No public program found | No public route found; presumably direct outreach | not found | not found | H200 (in that case) | not found | https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next |
| Vast.ai Startup Program | Dollar-for-dollar match on verified spend (examples $500/$1,000/$2,500) | Companies already shipping; "No upfront giveaways. No free trials." | Apply form | not found | not found | H100/H200/B200 on platform | Spend required | https://vast.ai/startup |
| Vast.ai EDU | not stated | "universities and research institutions" | heading only, no form visible | not found | not found | H200 listed | not found | https://vast.ai/education |
| Lambda Research Grant | "up to $5,000 in cloud credits" | "qualifying researchers" (not defined); [3rd-party] says academic affiliation | Typeform on page | not found | not found | Lambda Instances (GPU types not stated) | [3rd-party]: card + phone verification | https://lambda.com/research |
| Prime Intellect RL Residency (compute grants) | not stated | "limited number of residents"; individuals not excluded; RL envs/evals/open research | Typeform form.typeform.com/to/ibQawo5e | not found | not found | not stated | not found | https://www.primeintellect.ai/blog/rl-residency-retrospective |
| CloudRift AI Grant | $100-$1,000 GPU credits | "Anyone building something real", incl. hobbyists | Short online form | Every 2 weeks (2nd and 4th Tuesday) | not found | On-demand MI350X, L40S, 4090/5090; H100/H200 reserved only | not found | https://cloudrift.ai/ai-grant |
| inference.net grants | "up to $10,000 in free compute resources" | "developers and researchers working on open-source AI projects" | Form (name, email, project, GitHub) | rolling, time not stated | not found | not stated (may be inference only) | not found | https://inference.net/grants/ |
| Nebius research grants | "determined individually" | Academic only (postgrads, PhD, postdoc, faculty, accredited/non-profit researchers) | Proposal form, monthly cycles | Decision by end of month after review month | not found | GPU types not stated | not mentioned | https://nebius.com/nebius-research-grants |
| Google TPU Research Cloud | free TPU quota, amount/duration not stated ("temporary basis") | Anyone may apply; not limited to academia | Form on TRC site | rolling | not found | No (TPU, not GPU) | GCP other services not free | https://sites.research.google/trc/faq/ |
| Hugging Face community GPU grant | not stated | Spaces (demos), "side project" OK | Space settings -> apply for community grant | not found | temporary | No: Spaces hardware, max single GPU 80 GB A100; no H200/MI300X | n/a | https://huggingface.co/docs/hub/spaces-gpus |
| Hugging Face PRO | $9/mo; "$2 of included inference credits monthly"; 8x ZeroGPU quota | Anyone | Subscribe | instant | monthly | No training GPU | Yes | https://huggingface.co/pricing |
| Modal for Startups | up to $5k (bootstrapped), up to $25k (partner-VC) | Company-only (<5 yrs; "we do not grant credits to personal workspaces") | Form | not found | not found | Modal GPUs | not found | https://modal.com/startups |
| Together AI research credits | "a few hundred dollars" | Students, invite-only ("not widely available") | Form | not found | not found | Together platform | not found | https://www.together.ai/research-credits-program-request |
| NVIDIA Inception | "free cloud credits from NVIDIA and partners" (no amount) [3rd-party] | Company-only: incorporated, website, employs >=1 developer | Online application | not found | n/a | partner-dependent | n/a | https://www.nvidia.com/en-us/startups/ |
| NVIDIA Brev | none free; credits must be prepurchased | anyone (paid) | n/a | n/a | may expire | H100/H200 on Brev (paid) | Yes | https://www.nvidia.com/en-us/agreements/cloud-services/service-specific-terms-for-brev |
| Anthropic Claude Max | $100/mo (Max 5x), $200/mo (Max 20x) Claude API credits | Max/Team subscribers | Link Console org | n/a | monthly | No GPU (Claude API only) | n/a | https://support.claude.com/en/articles/17154008 |
| Claude for Startups | $1,000 API credits; up to $100,000 via partner VC [3rd-party press] | Company: institutional equity funding, founded <4 yrs | Form | rolling | not found | No GPU; first-party Claude API only | n/a | https://claude.com/programs/startups |
| ChatGPT Pro API credit benefit | $100/$200/$500 per month (= tier price) | Pro and Business; Plus excluded | Link API org after 7 days active | n/a | each billing cycle | No GPU (OpenAI API only) | n/a | https://help.openai.com/en/articles/20001626 |
| Microsoft for Startups (Founders Hub name retired) | up to $5,000 Azure (no affiliated investor); up to $150K over time | Company-only | Microsoft for Startups application | not found | not found | Azure GPUs (company account) | not found | https://learn.microsoft.com/en-us/startups/changes-microsoft-for-startups |
| Hackathons Dec 2026 - Feb 2027 with GPU credits | none found | - | - | - | - | - | - | https://developer.amd.com/events ; https://starfieldlabs.ai/ai-hackathons |

## AMD AI Developer Program and AMD Developer Cloud

- **Intro credit.** AMD's cloud-credit page: "A total of one hundred dollars ($100), roughly equivalent
  to 50 hours, in complimentary credit hours will be issued"; for program members; credit "requires
  account verification" and "availability and eligibility are subject to program terms and provider
  review"; expires 30 days after activation. https://developer.amd.com/cloud-credit/
- The program is "completely free and open to anyone" and gives "a complimentary $100 in AMD Developer
  Cloud credits"; "credits shall expire thirty (30) days from successful account creation or login
  through the designated link". https://www.amd.com/en/developer/ai-dev-program.html (via search
  snippet; the page itself timed out on fetch).
- **GPU and price.** Hosted by DigitalOcean. DO pricing page: "AMD MI300X ... $2.59 per hour" (1x),
  8x $20.72/h. https://docs.digitalocean.com/products/amd/details/pricing/ . A [3rd-party] walkthrough
  (2026-09-20) saw a single MI300X 192GB droplet at $1.99/GPU/h and expiry "in 30 days" in the console.
  https://lilting.ch/en/articles/amd-developer-cloud-credit-journey . AMD's "roughly 50 hours" matches
  ~$2/h. So $100 = about 38 h (at $2.59) to 50 h (at $1.99) of 1x MI300X 192 GB.
- **Card.** DO credits doc: "You must provide a valid payment method to use the credit"; one use per
  account; not usable on existing DO accounts; no production workloads.
  https://docs.digitalocean.com/products/amd/details/credits/ . Older AMD text: "A valid credit card is
  required at the time of account creation". (search snippet of
  https://amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html)
- **Approval time.** Request-form confirmation said "three-business-day turnaround" [3rd-party lilting.ch].
  Older AMD pages: 2-3 business days / "within three (3) business days" (search snippets).
- **Larger tier / more credit.** Member-perks page: request an introductory credit, then ask for
  additional credit after using it. https://developer.amd.com/member-perks/ . Cloud-credit page:
  members who used their intro credits submit a request via account.amd.com; the form asks how the
  first credit was used and how more would be used; project links help; "reviewed based on project
  details and availability". Amount not stated. https://developer.amd.com/cloud-credit/
  Older text: "additional complimentary hours may be offered at AMD's sole discretion"; 2025 AMD blog:
  "up to 50 additional hours" through programs like the ROCm Star Developer Certificate (search
  snippets; https://amd.com/en/blogs/2025/introducing-the-amd-developer-cloud.html). Contact:
  devcloudrequests@amd.com.
- **Who it is for.** "intended for independent developers and open-source project contributors
  involved with ML, low-level programming, and AI applications development" (search snippet,
  https://amd.com/developercloud). This project fits that wording well.
- **Other perks.** Token Lab: 5 points, 30 days (API only). Fireworks: separate $50 credit (search
  snippet). DeepLearning.AI Pro 1 month. Hackathon participation +300 points (merch only).
  https://developer.amd.com/member-perks/
- **Conflicts.** Older FAQ (100 hours, 60 days) and an older "25 hours, expire ten (10) days" offer
  predate the current $100/30-day terms. https://www.amd.com/content/dam/amd/en/documents/developer/developer-cloud-access-faq.pdf

## AMD Instinct Evaluation Program, University Program, Hot Aisle, TensorWave

- Evaluation program: "duration of evaluation and amount of capacity available varies by partner";
  an academic/researcher track lists "up to 1 year (based on proposal)"; one FAQ frames it as for
  "start-ups and companies"; response "within two weeks". Eligibility for an unaffiliated hobbyist is
  unclear. https://www.amd.com/en/developer/resources/cloud-access.html ,
  https://www.amd.com/en/products/accelerators/instinct/eval-request.html (search snippets).
- AMD University Program serves "educators, researchers, and students" (Core42 partner page snippet):
  academic. https://www.amd.com/en/products/accelerators/instinct/eval-request/core42.html
- **Hot Aisle.** Own site: pay-as-you-go via Stripe, "Credit card to running compute in under a minute";
  no free/open-source program found; 1x MI300X price not on homepage. https://hotaisle.xyz/ . Press
  headline (Tom's Hardware) says Hot Aisle is "pilot provider" for a broader AMD developer credit
  program; article body not retrievable, terms not found.
  https://www.tomshardware.com/pc-components/gpus/dr-lisa-su-broadens-amds-developer-credit-program-hot-aisle-to-serve-as-pilot-provider
- **TensorWave.** AMD-hosted form for a "free 72 hour AMD Instinct MI300X accelerator trial on
  Tensorwave"; "Allocation will be determined by Tensorwave" (search snippet; form page timed out, so
  required fields/company requirement not found). No TensorWave grant / "Beyond CUDA" credit program
  found. https://www.amd.com/en/forms/sign-up/mi-300x-trial-on-tensorwave.html

## Vast.ai

- alesha-pro model card: "Huge thanks to Vast.ai for sponsoring this open-weights research with a $500
  H200 compute grant". How it was obtained: not stated. https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next
- No public Vast.ai open-source/research grant page found. Startup Program is a spend match for
  shipping companies, "No upfront giveaways. No free trials." https://vast.ai/startup . Older article:
  "$2,500 in free GPU credits" for startups moving workloads. https://vast.ai/article/vast-ai-startup-program
- EDU page has an "Apply for EDU Pricing and Credits" heading, aimed at universities; no amounts.
  https://vast.ai/education
- Vast Showcase Contest allows fine-tuning an existing model (prizes not checked).
  https://vast.ai/showcase . Plausible route for the precedent: direct pitch to Vast.ai (not confirmed).

## Hugging Face

- Community GPU grants are for **Spaces** ("Do you have an awesome Space..."), applied from Space
  settings; temporary. Spaces hardware tops out at A100 80 GB single GPU (H100 removed Dec 2025);
  multi-GPU options (2x RTX PRO 6000 = 192 GB total) exist but are split across GPUs. Not a training
  route. https://huggingface.co/docs/hub/spaces-gpus
- PRO $9/mo: "8x ZeroGPU quota", "$2 of included inference credits monthly"; no training credits.
  https://huggingface.co/pricing

## Lambda

- "up to $5,000 in cloud credits" for "qualifying researchers"; Typeform application; deadlines and
  approval time not stated. https://lambda.com/research
- 2024 launch: rolling, "hundreds of researchers", mentoring. https://insidehpc.com/2024/12/lambda-launches-grant-for-ai-researchers-expands-research-program/
- [3rd-party] guide says academic affiliation expected and Lambda accounts need a card + phone.
  https://aicreditmart.com/ai-credits-providers/lambda-labs-research-grant-how-to-get-up-to-5000-2026/

## Prime Intellect

- RL Residency (post dated Nov 19, 2026): "supports open research through compute grants and personal
  mentorship"; "We accept a limited number of residents"; apply via form.typeform.com/to/ibQawo5e;
  amount and GPUs not stated. https://www.primeintellect.ai/blog/rl-residency-retrospective
- Older "Fast Compute Grants" "$500-$100k" (search snippet of https://www.primeintellect.ai/iclr, page
  now 404); status unknown.

## Other GPU grant routes found

- **CloudRift AI Grant**: $100-$1,000; open to hobbyists; reviewed every 2 weeks; on-demand catalog
  includes AMD MI350X; H100/H200 are reserved capacity (whether credits apply not stated); ask to
  mention CloudRift. https://cloudrift.ai/ai-grant
- **inference.net**: "up to $10,000 in free compute resources" for open-source AI projects; compute type
  not stated. https://inference.net/grants/
- **Nebius research grants**: academic only; amount per proposal. https://nebius.com/nebius-research-grants
- **JarvisLabs "$500"** research grant: only a [3rd-party] Tally form found; unverified.
  https://tally.so/r/WOpRXP . JarvisLabs H200 $4.59/GPU/h. https://jarvislabs.ai/h200
- **Zoltan's FLOPs**: 2025 one-off individual mini-grant (HF forum); Vast.ai not named; no current round.
  https://discuss.huggingface.co/t/zoltans-flops-gpu-mini-grant-1st-iteration/145030
- **Hyperbolic**: no grant program found (only $25 hackathon credits in Apr 2025).
  https://www.hyperbolic.ai/blog/monthly-recap-april-2025
- **Together AI**: research credits invite-only, students, "a few hundred dollars".
  https://www.together.ai/research-credits-program-request
- **Modal**: startups only; "we do not grant credits to personal workspaces". https://modal.com/startups
  Academic credits: no academic-specific terms found.

## NVIDIA

- Inception: must be incorporated, have a website, employ >=1 developer, <10 yrs old (company-only).
  https://www.nvidia.com/en-us/startups/
- Brev: credits must be prepurchased. https://www.nvidia.com/en-us/agreements/cloud-services/service-specific-terms-for-brev
- Developer Program: NIM API 1,000 credits (5,000 on request) are inference-API, not GPU rental
  (search snippet). https://developer.nvidia.com/developer-program

## Google TPU Research Cloud

- Anyone can apply; free Cloud TPU quota "on a temporary basis"; duration not stated; expected to share
  results openly. https://sites.research.google/trc/faq/
- HBM per chip: v4 32 GiB (https://docs.cloud.google.com/tpu/docs/v4), v5e 16 GiB
  (https://docs.cloud.google.com/tpu/docs/v5e), v5p 95 GiB usable / 96 physical
  (https://docs.cloud.google.com/tpu/docs/v5p), v6e 32 GB (https://docs.cloud.google.com/tpu/docs/v6e).
- Assessment (mine): a ~287 GB FP8 MoE needs >=4 v5p chips or ~10 v4/v6e chips sharded, via JAX or
  torch-xla, and TPUs do not run the CUDA/ROCm FP8 kernels. Impractical for this project.

## Hackathons Dec 2026 - Feb 2027

- AMD events page: AI DevDay Paris (Dec 12, 2026, in person) and Lemonade Developer Challenge (prize: a
  laptop); no GPU credits listed; nothing listed for Jan-Feb 2027. https://developer.amd.com/events
- lablab.ai now redirects to Starfield Labs: Ultimate AI Game Hackathon (Nov 30, 2026 - Jan 31, 2027)
  and Dark Factory Hackathon (Dec 14-21, 2026); neither lists compute.
  https://starfieldlabs.ai/ai-hackathons
- Last AMD x lablab event (ACT II, from July 6, 2026) gave MI300X access via AMD Developer Cloud; finished.
  https://lablab.ai/ai-hackathons/amd-developer-hackathon-act-ii (search snippet)
- None found that give MI300X/H200 credits to individuals in the window.

## Subscriptions and startup programs

- **Claude Max**: $100/mo (5x) or $200/mo (20x) Claude API credits; no cloud GPU partner credits found.
  https://support.claude.com/en/articles/17154008 . A Sept 2026 cloud-sessions bonus (Pro $100 / Max
  $250) was for Claude cloud sessions and its claim window closed Oct 7.
  https://support.claude.com/en/articles/17152539-cloud-sessions-bonus-credit-promotion
- **Claude for Startups**: company with institutional equity funding, <4 yrs; API credits only, not
  usable on AWS/GCP/Azure. https://claude.com/programs/startups ,
  https://anthropic.com/startup-program-official-terms
- **ChatGPT**: Pro and Business get API credits equal to the tier price ($100/$200/$500); "Plus, free
  trials subscriptions do not qualify"; no GPU partner perk found.
  https://help.openai.com/en/articles/20001626 (snippet via a localized copy:
  https://help.openai.com/sr-rs/articles/20001626-api-credits-benefit-for-eligible-chatgpt-subscriptions)
- **Microsoft for Startups**: Founders Hub name retired; up to $5,000 Azure credits for startups new to
  Azure without affiliated investor; up to $150K over time; company-level eligibility.
  https://learn.microsoft.com/en-us/startups/changes-microsoft-for-startups
- **GitHub / Copilot**: no compute or GPU credit perk found.

## Realistic routes for an individual (assessment)

1. AMD Developer Cloud $100 -> ~38-50 h of 1x MI300X 192 GB, within 30 days. Open to anyone, card on
   file, ~3 business days. High odds. Plan the run to fit the 30-day window.
2. AMD additional credit after using the $100: discretionary, amount unknown; an MIT adapter for a big
   MoE on MI300X, with HF links and results from round 1, matches "independent developers and
   open-source project contributors". Moderate odds.
3. Vast.ai direct pitch citing the alesha-pro precedent (no public form). Unknown, low-moderate odds.
4. CloudRift $100-$1,000 (MI350X on demand, 2-week cycle). Moderate odds for a small amount.
5. Lambda up to $5,000 / Prime Intellect residency / inference.net up to $10,000: open forms but vague
   or research-selective eligibility; low-moderate odds, slower.
6. Company-only or academic-only (skip): Vast Startup, Modal, NVIDIA Inception, Microsoft, Claude for
   Startups, Nebius, Together. TRC (TPU) and HF Spaces grants do not fit this workload.
