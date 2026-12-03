# Sign-up credits, free trials and referral bonuses for one ≥141 GB GPU (1x MI300X / 1x H200)

Desk research, public web pages only, read 2026-12-02. No accounts were created. Every amount below is
taken from the URL beside it. "3rd-party" marks a source that is not the provider's own page.
"Search snippet" means the provider page timed out or returned 403 to the fetcher and the figure comes from
the search engine's extract of that provider page (still the provider's own URL, but not read in full).
"Not found" means the pages read did not state it.

## Summary table

| Provider | Amount | Eligibility | How | Approval | Expiry | Covers 1x MI300X / 1x H200? | Card needed | URL (read 2026-12-02) |
|---|---|---|---|---|---|---|---|---|
| **AMD Developer Cloud** (runs on DigitalOcean) | **$100** (AMD AI Developer Program members); one 2026 AMD article says $50; older offer 25 h (≈$50) | Developers who join the free AMD AI Developer Program; individuals not excluded; new DO accounts only | Join program → "Claim Credit" / request form → redemption link | AMD discretion; older terms: deposited within 3 business days | 30 days (from deposit / activation; sources differ) | **Yes, 1x MI300X** — credit is MI300X-only; up to eight 1x MI300X droplets or one 8x | **Yes** (valid payment method) | amd.com/developercloud; docs.digitalocean.com/products/amd/details/credits/ and /limits/ |
| **Modal** | **$30 / month** (Starter, recurring) | Starter plan "for small teams and independent developers" | Automatic on Starter sign-up | Instant | Monthly reset, no rollover (3rd-party) | **1x H200: yes** (H200 SXM $0.001386/s ≈ $4.99/h → ≈6 h/month). MI300X not offered | Not on Modal's page; 3rd-party: no card to sign up | modal.com/pricing |
| **Lightning AI** | **up to 30 credits, 1 credit = $1** (5 on registration + 25 for adding a card), one-time | Free plan; phone number required | Automatic | Instant | 12 months | **1x H200 listed** ($4.50/h) with a **4-hour session limit** on the Free plan; 1 GPU/Studio, 2 concurrent → ≈6.7 h total. No MI300X | 5 credits no; 25 credits yes | lightning.ai/pricing; lightning.ai/docs/platform/overview/faq/billing.md |
| **RunPod** (referral) | Random **$5–$500**, "most will receive $5, about 96% $10 or less" (non-EU); EU fixed $5 | Brand-new user, signed up after 2025-06-15, **Google SSO sign-up**, load ≥$10 | Referral link | After $10 load | Not stated | Credit is account balance; **1x H200 listed** ($5.29/h secure, $3.59/h community). 1x MI300X not on pricing page | Need to load $10 | docs.runpod.io/accounts-billing/referrals; runpod.io/pricing |
| **Hyperbolic** (referral) | **$6** to referred user (+$5 to referrer) | New user; verify account; top up ≥$5 within 14 days | Referral link | On top-up | Not stated | Balance covers GPU instances (H200 listed historically, "beta" per 3rd-party); $5 deposit required to unlock GPU instances | Yes ($5 min purchase) | hyperbolic.ai/blog/referral-program (2025-05-02); hyperbolic.ai/docs/general/billing-payments |
| **Google Cloud** | **$300** | New customers (never paid GCP/Maps/Firebase); individuals not excluded | Automatic on trial sign-up | Instant | 90 days | **No.** Trial cannot add GPUs; must upgrade (credit carries over). H200 = A3 Ultra exists only as `a3-ultragpu-8g` (8 GPUs), reservation/Spot/Flex-start only. 1x H100 (`a3-highgpu-1g`) is 80 GB, below 141 GB | Yes | docs.cloud.google.com/free/docs/free-cloud-features; docs.cloud.google.com/compute/docs/gpus |
| **Azure** | **$200** | New Azure customers, one per customer | Automatic | Instant | 30 days | **No.** ND MI300X v5 = 8 GPUs (Standard_ND96isr_MI300X_v5); ND H200 v5 = 8 GPUs; no 1x size found. MS Q&A: free subscriptions not eligible for quota increases; GPU VMs generally unavailable on free trial | Yes (non-prepaid card, $1 hold) | azure.microsoft.com/en-us/free/; learn.microsoft.com (ND MI300X v5, ND H200 v5, Q&A 1616602) |
| **AWS** | **$100** on sign-up + up to $100 more from activities (Free plan, accounts from 2025-07-15) | New AWS customers only | Automatic + activities | Instant | 6 months (FAQ also says 12 for activity credits) | **No.** H200 = p5e/p5en.48xlarge, 8 GPUs only; 1x size p5.4xlarge is H100 80 GB. Free plan limits some services; upgrade keeps credits | Yes | aws.amazon.com/free/faqs/; aws.amazon.com/ec2/instance-types/p5 |
| **Oracle OCI** | **$300** | Not stated | Automatic | Instant | 30 days | **No.** H200 = BM.GPU.H200.8 (8 GPUs, bare metal); no 1x H200 VM found; MI300X shape not confirmed (pricing page 403). Non-enterprise tenancies start with GPU limit 0 | Yes | docs.oracle.com/iaas/Content/FreeTier/freetier.htm; blogs.oracle.com (H200 GA); docs.oracle.com data-science gpu-using |
| **DigitalOcean** (general) | Unclear: $200/60 days on old landing pages (they now redirect to the homepage); pricing FAQ example "$5 credit for 90 days" | Never a paying DO customer | Automatic | Instant | 60 or 90 days | 1x MI300X ($2.59/h) and 1x H200 ($4.47/h) exist as GPU Droplets (prices from 2026-08-01), but **no page found saying trial credit covers GPU Droplets**; new accounts report GPU/droplet limit increases refused until one billing cycle (community) | Yes | digitalocean.com/pricing; digitalocean.com/pricing/gpu-droplets; docs.digitalocean.com/platform/resource-limits/ |
| **DigitalOcean Startups (Hatch)** | Not quoted | Companies only (business email, company website) | Application | Not stated | Not stated | **No** — core credits exclude GPU Droplets (as of 2026-05-13) | — | digitalocean.com/startups |
| **Vultr** | Free credits "for up to 30 days", amount not stated on docs; $250/$300 only on 3rd-party/marketing pages | New accounts | Promo/coupon on sign-up | Not stated | 30 days | Not confirmed. MI300X "from $1.850/hour" (search snippet of vultr.com product page); 1x not confirmed; Vultr MI355X page describes 8-GPU plans | Payment method required ($0 card link) | docs.vultr.com/platform/create-an-account; vultr.com/products/cloud-gpu/amd-mi325x-mi300x/ (403) |
| **Nebius** | Free trial **suspended as of 2026-07-13**; Builder Program up to $50 ($25 + $25) | Builder members after verification | Application/verification | Not stated | Not stated | Not stated whether covers H200 | Card for promo codes ($25 charge added to balance) | docs.nebius.com/signup-billing/free-trial; nebius.com/builders-terms-and-conditions |
| **Lambda** | No general sign-up credit found; $1,000 for NVIDIA Inception members; YC offer | Companies (Inception, YC) | Application | — | — | — | Yes (3rd-party) | lambda.ai/nvidia-inception; lambda.ai/y-combinator-compute-offer |
| **Vast.ai** | Referred user: **nothing stated**; referrer earns 3% of referee's lifetime spend | — | — | — | — | — | — | docs.vast.ai/guides/reference/referral-program |
| **Prime Intellect** | None on compute page (older limited-time "up to 3 h free H100" landing page, may be expired) | — | — | — | — | 1x H200 $5.48/h on-demand; MI300X not listed | — | primeintellect.ai/compute; primeintellect.ai/compute/nvidia-h100s |
| **Hot Aisle** | None found | — | — | — | — | 1x MI300X rentals exist (price not on own homepage; 3rd-party $1.99–$2.99/h) | Yes (card to provision) | hotaisle.xyz; amd.com eval-request/hot-aisle |
| **TensorWave** | AMD-sponsored **72-hour MI300X trial**, allocation at TensorWave's discretion | Application via AMD form | Application | Discretionary | 72 h | Unclear whether 1x | Not stated | amd.com/en/forms/sign-up/mi-300x-trial-on-tensorwave.html |
| **Thunder Compute** | $20 for **US students only**; referral: referrer 3%, referred user nothing stated | Students | .edu sign-up | — | — | No (student credit for A6000/L40; H200 not listed) | — | thundercompute.com/students; thundercompute.com/referral |
| **Paperspace** | Now DigitalOcean; new users told to sign up through DO | — | — | — | — | see DigitalOcean | — | digitalocean.com/solutions/paperspace-joins-digitalocean |
| **Shadeform** | None found | — | — | — | — | Marketplace; GPU list not shown on homepage | Not stated | shadeform.com |
| **Crusoe** | No sign-up credit; only GB200 programs (up to $100,000, discretionary application) | Applicants | Application | Discretionary | — | No (GB200 NVL72 only) | Billing info to start | docs.crusoecloud.com/create-an-account; crusoe.ai/build |

## Bottom line for a 1x MI300X / 1x H200 job of 10–60 h

Credits that can actually be spent on a single ≥141 GB GPU:

1. **AMD Developer Cloud: $100, MI300X only, 30 days.** At DigitalOcean's 1x MI300X rate of $2.59/h
   (from 2026-08-01) that is about 38 h. Members can ask for more after using the first credit (AMD
   member-perks page). Card required; new DigitalOcean account; testing or development only.
2. **Modal: $30/month on H200**, about 6 h a month at ≈$4.99/h. It recurs, so 2 months is about 12 h.
   Serverless containers, not a VM.
3. **Lightning AI: up to $30 one-time** (5 + 25 with card), H200 at $4.50/h, about 6.7 h, with a 4-hour
   session cap on the free plan.
4. **RunPod referral:** usually $5–$10 (96% get ≤$10) after a $10 load; 1x H200 from $3.59/h.
5. **Hyperbolic referral:** $6 after a $5 top-up.

Credits that **cannot** pay for one ≥141 GB GPU: Google $300 (trial blocks GPUs; H200 only in 8-GPU
`a3-ultragpu-8g`), Azure $200 (MI300X/H200 only 8-GPU sizes, no free-account quota), AWS $100–$200
(H200 only in 8-GPU p5e/p5en), OCI $300 (8-GPU bare metal, GPU limit 0), DigitalOcean Startups (GPU
excluded, company-only), Nebius (trial suspended), Lambda/Crusoe (company/application programs), Vast.ai
and Thunder Compute (nothing for the referred user; Thunder student-only).

Uncertain: DigitalOcean general trial (amount now unclear, GPU coverage not stated, new-account GPU limits);
Vultr (amount not on its own docs; 1x MI300X not confirmed); TensorWave 72 h trial (application, size not
stated).

## Detail and sources

### AMD Developer Cloud (DigitalOcean-hosted)
- "$100 in AMD Developer Cloud credits" for AMD AI Developer Program members, "applies only to use on AMD
  Instinct MI300X GPUs"; ≈"50 hours" in AMD's articles (at the earlier $1.99/h rate). Search snippets of
  https://amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html and
  https://www.amd.com/en/developer/resources/technical-articles/2026/how-to-claim-amd-cloud-credits.html
  (both timed out on direct fetch). The 2026 how-to article snippet says "$50 in credits, valid for 90 days";
  the FAQ PDF snippet says "thirty (30) days from the date of deposit"
  (https://www.amd.com/content/dam/amd/en/documents/developer/developer-cloud-access-faq.pdf). Conflict: trust
  the confirmation email.
- Older terms: "initial 25 hours", "approximately $50", "expire ten (10) days", "deposited ... within three (3)
  business days" (snippets of https://amd.com/en/blogs/2025/introducing-the-amd-developer-cloud.html).
- Member perks: "Claim Credit"; can request additional credit after the first allotment
  (https://developer.amd.com/member-perks/).
- DigitalOcean: "You must provide a valid payment method to use the credit"; once per account; cannot be used on
  existing DO accounts; testing/development only (https://docs.digitalocean.com/products/amd/details/credits/).
- "You can provision up to eight AMD MI300X GPU Droplets or one 8x AMD MI300X GPU Droplet using an AMD Developer
  Cloud credit" (https://docs.digitalocean.com/products/amd/details/limits/).
- DO 1x MI300X $2.59/GPU-h; 1x H200 $4.47/GPU-h; "New pricing is effective as of August 1, 2026"
  (https://www.digitalocean.com/pricing/gpu-droplets).

### Modal
- Starter: "$30/month" free compute; "Built for small teams and independent developers"; 10 GPU concurrency;
  H200 SXM $0.001386/s; MI300X not listed; academics up to $10k (application) (https://modal.com/pricing).
- No card to sign up, credits reset monthly: 3rd-party
  (https://aicreditmart.com/ai-credits-providers/modal-free-tier-how-to-get-30-month-in-compute-credits-2026/);
  a 3rd-party directory (freetier.co) says card required — conflict.

### Lightning AI
- "Up to 30 credits to start" (5 on registration, 25 for adding a card), expire after 12 months; phone number
  required; Free plan 4-hour session limit for A100/H100/H200; 1 GPU per Studio, 2 concurrent; H200 $4.50/h
  (https://lightning.ai/pricing).
- "1 Lightning AI credit = $1 US dollar" (https://lightning.ai/docs/platform/overview/faq/billing.md).

### RunPod
- Referral: both sides get a bonus "after they load $10"; non-EU "random weighted bonus between $5 and $500";
  EU "$5"; "most will receive a bonus of $5, with about 96% receiving $10 or less"; must "sign up using Google
  SSO", first-time user, signed up after June 15, 2025 (https://docs.runpod.io/accounts-billing/referrals).
- 1x H200: $5.29/h secure, $3.59/h community; 1x MI300X not on the page; no sign-up credit mentioned
  (https://www.runpod.io/pricing).

### Hyperbolic
- Referred user "$6", referrer "$5", after referee "tops up $5 or more within 14 days" (post dated 2025-05-02,
  https://www.hyperbolic.ai/blog/referral-program).
- "minimum $5" purchase; a $5 deposit upgrades to Pro, "required before you can create GPU instances"; a "$1
  phone verification credit" is mentioned (https://hyperbolic.ai/docs/general/billing-payments).

### Google Cloud
- "$300 in free Welcome credit", 90 days; card required; trial cannot "Add GPUs to your VM instances"; upgrade
  keeps remaining credit within the original 90 days; no quota increases during trial
  (https://docs.cloud.google.com/free/docs/free-cloud-features).
- A3 Ultra (H200): only `a3-ultragpu-8g` (8 GPUs); "Unreserved on-demand capacity isn't available"; use
  reservations, Spot or Flex-start. `a3-highgpu-1g` = 1x H100 (80 GB), Spot/Flex-start only
  (https://docs.cloud.google.com/compute/docs/gpus).

### Azure
- "$200 credit to use on Azure services within 30 days"; needs phone, non-prepaid card, Microsoft/GitHub
  account; $1 hold; one per new customer; upgrade keeps remaining credit until day 30
  (https://azure.microsoft.com/en-us/free/).
- Standard_ND96isr_MI300X_v5: 8 GPUs
  (https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/ndmi300xv5-series);
  ND H200 v5: 8 GPUs (https://learn.microsoft.com/en-us/azure/virtual-machines/sizes/gpu-accelerated/nd-h200-v5-series).
- Microsoft Q&A: free subscriptions not eligible for quota increases; high-performance GPU VMs generally not
  available on free trial (https://learn.microsoft.com/en-us/answers/questions/1616602/free-credits-do-not-allow-launching-gpu-accelerate,
  https://learn.microsoft.com/en-us/answers/questions/749877/gpu-based-virtual-machine-on-free-trial-subscripti) — forum answers, not policy pages.

### AWS
- "$100 upon sign-up" + up to $100 more; new customers only; Free plan limited to a subset of services;
  upgrading keeps credits; expiry 6 months (FAQ also says 12 months in one section)
  (https://aws.amazon.com/free/faqs/; https://aws.amazon.com/about-aws/whats-new/2025/07/aws-free-tier-credits-month-free-plan).
- p5.4xlarge = 1x H100 80 GB; P5e/P5en "up to 8 NVIDIA H200", p5en.48xlarge size only
  (https://aws.amazon.com/ec2/instance-types/p5; https://aws.amazon.com/about-aws/whats-new/2024/12/amazon-ec2-p5en-instances-generative-ai-hpc-generally-available).

### Oracle OCI
- "$300 of cloud credits that are valid for up to 30 days"; phone + card; resources reclaimed unless upgraded
  (https://docs.oracle.com/iaas/Content/FreeTier/freetier.htm).
- BM.GPU.H200.8, 8 GPUs, $10/GPU-h list (https://blogs.oracle.com/cloud-infrastructure/now-ga-largest-ai-supercomputer-oci-nvidia-h200).
- Non-enterprise tenancy "by default ... zero limit" for GPU (https://docs.oracle.com/en-us/iaas/data-science/using/gpu-using.htm).
- MI300X shape and price: not found (https://www.oracle.com/cloud/compute/gpu/pricing returned 403).

### DigitalOcean (general)
- $200 / 60-day trial terms appear only in search snippets of try.digitalocean.com landing pages (e.g.
  https://try.digitalocean.com/freetrialoffer), which now 302-redirect to the homepage; the homepage shows no
  trial offer. The pricing FAQ uses the example "$5 credit for 90 days" (https://www.digitalocean.com/pricing).
  Current amount: not confirmed.
- GPU coverage of the trial: not found. Community reports of droplet-limit increases refused for new accounts
  until "a minimum of one billing cycle" (https://www.digitalocean.com/community/questions/declined-increase-in-droplet-limit-how-long-a-billing-history-is-needed) — anecdotal.
- Startups program: credits exclude "GPU Droplets, Bare Metal GPUs, Dedicated Inference" as of 2026-05-13;
  business email + company website required (https://www.digitalocean.com/startups).

### Vultr
- "free credits for up to 30 days"; payment method required ("$0.00 deposit" card link)
  (https://docs.vultr.com/platform/create-an-account). Dollar amount not on Vultr's own docs; $250/$300 and a
  referral payout appear only on 3rd-party/coupon pages (https://grabon.com/vultr-coupons/). vultr.com/coupons
  returned 403.
- MI300X "starting price of $1.850 / Per hour" (search snippet of
  https://www.vultr.com/products/cloud-gpu/amd-mi325x-mi300x/, 403 on fetch); 1x not confirmed.

### Nebius
- "The free trial program in Nebius AI Cloud has been suspended as of July 13, 2026" (https://docs.nebius.com/signup-billing/free-trial).
- Builder Program: $25 after verification + $25 about 30 days later, max $50 (search snippet of
  https://nebius.com/builders-terms-and-conditions). GPU coverage not found.

### Lambda
- No general sign-up credit found on Lambda's pages. $1,000 for NVIDIA Inception members (https://lambda.ai/nvidia-inception);
  YC companies apply (https://lambda.ai/y-combinator-compute-offer). Old $150 sign-up credit "retired"
  (3rd-party forum, https://forums.fast.ai/t/lambda-gpu-cloud-for-deep-learning-a100s-at-1-10-gpu-hr-150-sign-up-credit/100942).

### Vast.ai
- Referrer earns 3% of lifetime spend; nothing stated for the referred user (https://docs.vast.ai/guides/reference/referral-program).

### Prime Intellect
- No credits on https://www.primeintellect.ai/compute; 1x H200 $5.48/h; MI300X not listed. Limited-time "up to
  3-hours of free compute" for first H100s (search snippet of https://www.primeintellect.ai/compute/nvidia-h100s; may be expired).

### Hot Aisle
- Homepage: credit-card provisioning, per-minute billing, no free credit or trial mentioned (https://hotaisle.xyz/).
  1x MI300X $1.99–$2.99/h only from 3rd-party trackers (https://getdeploying.com/hotaisle,
  https://gpuperhour.com/providers/hot-aisle/mi300x).

### TensorWave
- "free 72 hour AMD Instinct MI300X accelerator trial on Tensorwave", allocation determined by TensorWave
  (search snippet of https://www.amd.com/en/forms/sign-up/mi-300x-trial-on-tensorwave.html). Size and
  individual eligibility not found.

### Thunder Compute
- $20 for students at US universities, A6000/L40 (search snippet of https://thundercompute.com/students).
- Referral: referrer 3% in credits; referred user not stated; H200 not listed (https://www.thundercompute.com/referral).

### Paperspace, Shadeform, Crusoe
- Paperspace: new users should sign up through DigitalOcean (https://www.digitalocean.com/solutions/paperspace-joins-digitalocean).
- Shadeform: no credit/trial/referral on https://shadeform.com/.
- Crusoe: "create an account and add billing information" (https://docs.crusoecloud.com/create-an-account);
  only discretionary GB200 credit programs (https://crusoe.ai/build).
