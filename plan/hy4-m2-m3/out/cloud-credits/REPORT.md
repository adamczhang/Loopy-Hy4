# Cloud credits for the Hy4 pilot and full run: research report

Read date for every source below: **2026-12-03** (research only: no sign-ups, no forms submitted, nothing personal sent).
Job: one GPU with at least 141 GB, ideally 1x MI300X 192 GB (ROCm). Pilot: 150 steps, about 10-15 GPU-hours, within
about 1 week. Full run: $50-200, in 2-4 weeks. Total budget $350.

## 1. AMD Developer Cloud credit: the exact terms

| Item | Finding | Source |
|---|---|---|
| Amount | "$100, roughly equivalent to 50 hours." The 50 hours assumes the old $1.99/h rate; the console's own price is now **$2.59/h for 1x MI300X**, so $100 ≈ **38.6 GPU-hours** | [S1], [S3] |
| GPUs | MI300X only ("applies only to use on AMD Instinct MI300X GPUs"). 1x (192 GB, 20 vCPU, 240 GB RAM, 720 GB boot + 5 TB scratch NVMe) or 8x. Up to eight 1x droplets or one 8x droplet on credit. Region ATL1 | [S1], [S4], [S5] |
| Not covered | Volumes, object storage, backups. **A powered-off droplet is still billed**; charges stop only when it is destroyed | [S1] |
| Expiry | 30 days. The cloud-credit page says from "successful account creation or login through the designated link"; the FAQ says "from the date of deposit." Treat it as 30 days from the approval email to be safe | [S2], [S1] |
| Eligibility | "Independent developers and open-source project contributors" in ML, low-level programming and AI. AMD decides "in its sole discretion, based on the intended use case (e.g., inference, training, finetuning), and a detailed description". An individual can join: the program sign-up's company field says to enter "None" if not affiliated. US export-control limits only (E:1/E:2 countries) | [S1], [S7] |
| Card | **Required.** "You must provide a valid payment method to use the credit." After the credit is used, the card is charged at standard rates automatically | [S4b], [S1] |
| Console | AMD Developer Cloud runs on DigitalOcean: `amd.digitalocean.com` (also `devcloud.amd.com`), signed in with AMD single sign-on. It is a separate team from any ordinary DigitalOcean account, and the credit cannot be used on an existing DigitalOcean account | [S1], [S2], [S4], [S4b] |
| Approval time | 2-3 business days ("Wait 2–3 business days for approval"); the FAQ says credits are deposited within 3 business days of approval and appear on "My AMD Home" | [S6], [S1] |
| One option only | The member page offers one introductory option: **AMD Instinct Developer Cloud ($100)** or Fireworks AI ($50, inference API, 90 days). Pick Developer Cloud | [S2], [S6] |
| More credit | "Need additional credits?": members who used the introductory credit can request more ("Tell us how you used your initial credit and how you plan to use additional credit... relevant project links help"). Granted at AMD's discretion | [S2] |
| Use limits | One per account, not transferable, testing and development only (no production, no crypto mining) | [S4b] |

**How to apply (3 steps, owner does them):**
1. Join the AMD AI Developer Program (free): https://www.amd.com/en/developer/ai-dev-program.html → sign-up form
   [S7] asks: **First name, Last name, E-mail, Company/University ("None" if not affiliated), Location (country),
   Language**, interest checkboxes (Cloud/data center; Laptop/tablet/mini PC; Workstation/desktop; Edge devices), and an
   optional marketing-consent box. A confirmation email follows; it creates the AMD account (one account for everything).
2. Log in at developer.amd.com → Member Perks → Cloud Credits (https://developer.amd.com/cloud-credit/) → "Request
   introductory credit" (form at account.amd.com, login-gated, so its exact field limits could not be read). AMD's
   how-to lists the fields as **affiliation, job function, intended use, and a public profile (LinkedIn, GitHub,
   etc.) for verification** [S6]. Choose "AMD Instinct Developer Cloud".
3. On approval (email), sign in at https://amd.digitalocean.com/login through the credit link, add a card, and create a
   1x MI300X droplet. An alternate route: the console's GPU Droplet create page has a banner to request credits [S4b].

**Our application text** (`amd-credit-application.md`): short version 59 words / 377 characters, long version 147 words /
883 characters. The form's box limit could not be seen (behind login). Typical limits on AMD's Marketo forms are 2,000
characters [S8], so both should fit; paste the long one and fall back to the short one if the box is smaller. Answers
to prepare: affiliation "None / independent", job function "Developer" (or "Engineer"), intended use "Training". The
**public profile is the one gap**: the text has none, and the form asks for a GitHub or LinkedIn link. A GitHub page
with the trainer or this project helps both this and a later "additional credits" request.

## 2. Other credit deals (individual in the US, now)

| Deal | Amount | Hardware ≥141 GB? | Individual? | Expiry | Effort / approval | Fit | Source |
|---|---|---|---|---|---|---|---|
| **AMD Developer Cloud intro credit** | $100 (≈38.6 h 1x MI300X at $2.59) | MI300X 192 GB | Yes | 30 days | ~15 min, card; 2-3 business days | **Best**: covers the pilot and part of the full run | [S1]-[S7] |
| **AMD additional credit** | Unstated, discretionary | MI300X | Members who used the intro credit | Unstated | Short form + project links; review | Good for the full run | [S2] |
| TensorWave 72-hour MI300X trial (via AMD form) | 72 h "allocation determined by Tensorwave" | MI300X | Form needs Company and **Phone** (required); the campaign dates from 2024-11 | Unstated | ~5 min; unknown | Long shot (business evaluation) | [S8], [S9] |
| Lambda Research Grant | "Up to $5,000 in cloud credits" | B200 180 GB ($7.69-7.99/h); H200 not on the price list | "Qualifying researchers"; individual eligibility unstated | Unstated | Typeform (https://form.typeform.com/to/Wn8YWMIj), ~20-30 min; unknown | Long shot, high value; CUDA | [S10] |
| Vultr new-account credit | Vultr docs mention "$250 in free credits on a new account"; amounts vary $100-300 by campaign | Vultr has MI300X (mostly 8x), MI325X/MI355X; 1x availability **unverified** (site blocks automated reads) | Yes, new accounts, card or PayPal | Usually 30 days (third-party) | ~10 min; instant | Check before relying on it | [S11] |
| Lightning AI free tier | ~30 credits ≈ "~50 GPU hours on interruptible" small GPUs; H200 $4.50/h → ~6 h | H200 141 GB, **4-hour session limit** | Yes ("students and hobbyists"); phone check, no card (card adds 25 credits) | 12 months | ~5 min; instant | Free **H200/CUDA kernel check** only | [S12] |
| Modal Starter | $30/month free | H200 (~$4.54-4.99/h → ~6 h/month), B200 | Yes | Monthly | ~5 min; instant; card status conflicting | Free H200/CUDA check only | [S13] |
| DigitalOcean signup credit | $5 (the $200 trial is gone; the URL redirects to the homepage) | Applies to GPU Droplets (MI300X $2.59/h, H200 $4.47/h) | Yes, card needed | 90 days | trivial | Negligible | [S14] |
| Hot Aisle | No credit or program found | MI300X 1x VM $2.99/h | Card via Stripe | n/a | n/a | Paid fallback | [S15] |
| Crusoe | No individual credit (a $50M pledge to a White House initiative is not an individual offer) | MI300X ~$3.45/h, H200 ~$5.40/h (read from a flattened table) | n/a | n/a | n/a | No | [S16] |
| RunPod, Vast.ai, DigitalOcean Startups, Nebius startup/JPM offer | Company-only programs (RunPod $1k/$5k startups; Vast spend-match; DO paused, excludes GPUs) | — | **No** | — | — | No | [S14], [S17], [S18] |
| Nebius Research Grants | Academic proposals, yearly cycle (2026-27 decided Q3-Q4 2026) | H200, B200 | Academic | — | — | No | [S19] (site blocked reads; aggregator) |
| Google Cloud $300 trial | GPUs blocked on trial accounts | — | — | 90 days | — | **No** | [S20] |
| Google TPU Research Cloud | Free TPUs, anyone can apply | TPU only (not ROCm/CUDA) | Yes | Temporary | — | No (TPU) | [S21] |
| AWS Research Credits | Faculty, staff, students at accredited institutions; 90-120 day review | — | **No** | — | — | No | [S22] |
| AWS Free Tier / Azure $200 | Select services; Azure needs a paid upgrade to raise GPU quota | — | — | 6 mo / 30 days | — | No | [S22], [S23] |
| NAIRR Pilot | US institutions; institutional email required | — | **No** | — | — | No | [S24] |

On-demand fallback prices read today (1 GPU): DigitalOcean MI300X $2.59/h [S14]; AMD Dev Cloud MI300X $2.59/h [S3];
Hot Aisle MI300X $2.99/h [S15]; TensorWave MI300X "starting at $1.71/GPU HR" (single-GPU on-demand unclear) [S9];
Hyperbolic H200 from $3.99/h [S25]; RunPod H200 $5.29/h Secure, $3.59/h Community [S17]; DigitalOcean H200 $4.47/h
[S14]; Prime Intellect H200 $5.48/h [S25].

## 3. Recommendation (ranked by expected dollars for our job ÷ effort)

1. **AMD Developer Cloud $100 credit: apply now.** Highest value per minute (≈$100 of MI300X for ~15 minutes of the
   owner's time). Approval takes 2-3 business days, which matches the pilot being ~1 week out. **Hold off clicking the
   activation link until the pilot is staged** (the clock may start at the link), but if the clock starts at deposit
   the 30 days still cover the pilot (week 1) and the start of the full run (weeks 2-4). Pilot (~10-15 h) uses
   $26-40; the remaining ~$60 runs ~23 h of the full run. Destroy the droplet between sessions (powered-off is billed)
   and keep checkpoints off the droplet (it and its data are destroyed when credit ends without a card).
   *Owner does:* join the program (name, email, country, "None" for company), then the credit form (affiliation,
   job function, intended use, **a public GitHub or LinkedIn link**); add a card at activation. No KYC beyond the card.
2. **AMD "additional credits" request: right after the pilot.** Same portal; cite the pilot results and a public
   repo link. It could cover the full run at $0. ~15 min.
3. **Lightning AI free tier: now, optional, ~5 min.** Gives free H200 time (4-hour sessions) to check the trainer's
   Triton kernels on CUDA in case the H200 fallback is needed. Phone number required, no card. (Modal's $30/month is
   the same use if Lightning is not wanted.)
4. **Lambda Research Grant: optional long shot, ~20-30 min.** Up to $5,000 but individual eligibility unstated; B200
   180 GB fits the memory need, CUDA only. Apply only if the owner wants a fallback; no time pressure since terms
   don't state an expiry.
5. **TensorWave 72-hour trial: skip unless the AMD credit is refused.** Requires company name and phone number, and
   the campaign form is from 2024; low odds for an individual.

Not worth applying: Vultr promo until 1x MI300X availability is confirmed by the owner in a browser; all
company/academic programs (RunPod, Vast, DO Startups, Nebius, AWS Research, NAIRR); Google/Azure trials (no GPUs).

**Expected cost with this plan:** pilot $0 (AMD credit); full run $0-140 out of pocket depending on the additional
credit (≈$60 of the intro credit remains for it); paid fallback DigitalOcean MI300X $2.59/h, then Hot Aisle $2.99/h.

## Sources (all read 2026-12-03)

- [S1] AMD Developer Cloud page and FAQ: https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html
- [S2] AMD member Cloud Credits page (options, $100 terms, additional credits): https://developer.amd.com/cloud-credit/
- [S3] AMD Developer Cloud GPU pricing (DigitalOcean docs; MI300X $2.59/h, 8x $20.72/h): https://docs.digitalocean.com/products/amd/details/pricing/
- [S4] Limits (up to eight 1x or one 8x on credit; separate teams): https://docs.digitalocean.com/products/amd/details/limits/ ; Availability (ATL1): https://docs.digitalocean.com/products/amd/details/availability/
- [S4b] AMD Developer Cloud credits (payment method required; one-time; testing only; last verified 23 Nov 2026): https://docs.digitalocean.com/products/amd/details/credits/
- [S5] 1x/8x configurations: [S1]
- [S6] AMD how-to "Free GPU Credits for AMD AI Developers" (Jun 22, 2026; form fields, 2-3 days, 30 days after activation, Fireworks $50): https://www.amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html
- [S7] AMD AI Developer Program page: https://www.amd.com/en/developer/ai-dev-program.html ; sign-up form: https://www.amd.com/en/registration/ai-dev-program-sign-up-form.html
- [S8] AMD form "MI300X trial on TensorWave" (Marketo form 3828: fields, 2,000-char text boxes): https://www.amd.com/en/forms/sign-up/mi-300x-trial-on-tensorwave.html
- [S9] TensorWave: https://tensorwave.com/products/accelerators/amd-mi300x ; AMD eval page: https://www.amd.com/en/products/accelerators/instinct/eval-request/tensorwave.html
- [S10] Lambda research grant: https://lambda.com/research ; pricing: https://lambda.com/pricing
- [S11] Vultr Cloud GPU overview ("$250 in free credits on a new Vultr account"): https://docs.vultr.com/product-overviews/cloud-gpu ; promo codes: https://docs.vultr.com/support/platform/billing/how-can-i-add-a-promotional-code ; vultr.com pricing/promo pages returned 403
- [S12] Lightning AI pricing: https://lightning.ai/pricing
- [S13] Modal pricing: https://modal.com/pricing ; academics: https://modal.com/academics
- [S14] DigitalOcean GPU pricing: https://www.digitalocean.com/pricing/gpu-droplets ; signup credit: https://docs.digitalocean.com/platform/billing/signup-credit/ ; startups: https://www.digitalocean.com/startups
- [S15] Hot Aisle pricing: https://hotaisle.xyz/pricing ; AMD eval page: https://www.amd.com/en/products/accelerators/instinct/eval-request/hot-aisle.html
- [S16] Crusoe pricing: https://crusoe.ai/cloud/pricing
- [S17] RunPod pricing: https://www.runpod.io/pricing ; startup program: https://www.runpod.io/startup-program
- [S18] Vast.ai startup program: https://vast.ai/startup
- [S19] Nebius research grants (nebius.com returned 403; via aggregator): https://aifree.dev/offer/nebius-research-grants
- [S20] Google Cloud free trial: https://docs.cloud.google.com/free/docs/free-cloud-features
- [S21] Google TRC: https://sites.research.google/trc/about/
- [S22] AWS Cloud Credit for Research: https://aws.amazon.com/government-education/research-and-technical-computing/cloud-credit-for-research/ ; AWS Free Tier: https://aws.amazon.com/free/
- [S23] Azure free account: https://azure.microsoft.com/en-us/pricing/offers/ms-azr-0044p/
- [S24] NAIRR Pilot: https://nairrpilot.org/opportunities/allocations
- [S25] Hyperbolic: https://hyperbolic.ai/marketplace ; Prime Intellect: https://www.primeintellect.ai

## Open points

- The credit request form's character limit (login-gated) and the exact expiry start (link vs. deposit) are unconfirmed;
  the owner sees both when logged in.
- Vultr: whether new-account credit runs a single MI300X is unverified (site blocks automated reads).
- Third-party sources still cite an older "25 hours / $50, 10 days" AMD offer; AMD's own pages read today say $100 / 30 days.
