# Cloud autonomy check A: can an agent run a 1x MI300X / H200 job end to end?

All pages and public API endpoints were read on 2026-12-02. This was desk research only: no accounts, logins, or spending. "Not found" means the public pages I read did not say. Prices are copied from the cited pages or public API responses; none come from memory.

## Summary

| Provider | Tool / API | Full lifecycle by API/CLI | Human-only steps | Hard spend cap | 1x MI300X now | 1x H200 now | Source (read 2026-12-02) |
|---|---|---|---|---|---|---|---|
| RunPod | `runpodctl`, REST + GraphQL API | Yes. Create with GPU id, image, disk and volume sizes; SSH; `send`/`receive`; stop/delete; `runpodctl user` shows balance | Account, card, API key. KYC only for crypto. Default $80/h spend limit (support raises it) | **Yes, prepaid.** At $0, all Pods stop; Pods without a network volume are **terminated** (data lost). No grace period documented | **Listed but no stock.** GraphQL: `AMD Instinct MI300X OAM`, Secure Cloud only, stockStatus `null` | **Yes.** stockStatus `Medium`; $5.29/h Secure, $3.59/h Community | https://docs.runpod.io/references/billing-information , https://api.runpod.io/graphql |
| Vast.ai | `vastai` CLI / Python SDK, REST | Yes. Search offers, create with image and `--disk`, register SSH key, `vastai copy`, stop/destroy, `show user` (balance) | Account, add card or crypto, API key (scoped keys can exclude billing) | **Yes, prepaid.** At $0, instances stop; deletion is scheduled after a short negative-balance grace. With a saved card, the card is charged instead (so no cap) | **No.** 0 offers in public bundle search | **Yes.** 4 x `H200` (from $2.50/h, NJ US) + 12 x `H200 NVL` | https://docs.vast.ai/documentation/reference/billing , https://console.vast.ai/api/v0/bundles/ |
| DigitalOcean GPU Droplets | `doctl`, API v2, `godo`/`pydo` | Yes. Create (`gpu-mi300x1-192gb`, `gpu-h200x1-141gb`), SSH keys, 720 GiB boot + 5 TiB scratch, scp, delete; balance via billing API | Account; possible new-account verification; **resource limits by trust tier** (raise by prepayment or a console "Request an increase"); default GPU limit for new teams not found | **No.** Postpaid monthly. Spend alerts send email only. Powering off does not stop billing | Self-serve; ATL1 only | Self-serve; NYC2, ATL1 | https://docs.digitalocean.com/products/droplets/details/features/ |
| AMD Developer Cloud | Runs on DigitalOcean; docs at docs.digitalocean.com/products/amd show `doctl` + API v2 | Probably the same as DO (the docs show `doctl` and API create). Whether an ADC team token works on api.digitalocean.com is not stated | AMD AI Developer Program account. The free $100 credit needs an **application and AMD approval** (credits within 3 business days, expire in 30 days). Pay-as-you-go needs a card | Credit system (no detail found). Pay-as-you-go cap: not found | 1x MI300X is the "Small" configuration; live stock not public | n/a (AMD only) | https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html , https://docs.digitalocean.com/products/amd/details/limits/ |
| Hot Aisle | `hotaisle` CLI (Go), REST API (Swagger) | Yes per the API spec. List available VMs, provision, SSH keys, start/stop/delete, `GET /teams/{team}/balance/`. Buying credits returns a Stripe Checkout URL (a human pays) | Email-code login, Stripe payment. KYC not mentioned | **Yes, prepaid credits.** At minimum balance, resources and data are **permanently deleted**. Auto-rebill is optional and has a monthly cap | Offered: 1x VM $2.99/GPU/h, 12 TB NVMe. Live availability needs an API token | n/a | https://hotaisle.xyz/pricing , https://admin.hotaisle.app/api/docs/swagger.json |
| TensorWave | None found | **No** documented self-serve API | Sales-led ("Book A Call"); FAQ says on-demand is "planning to launch ... soon" | n/a | No self-serve | n/a | https://docs.tensorwave.com/welcome-to-tensorwave/faq |
| Vultr | `vultr-cli`, API v2 | Lifecycle API exists, but no fitting plan | Payment method required before deploying; GPU limits for new accounts not found | Not found (no hard cap found) | **No 1x.** MI300X only as 8x bare metal, $31.92/h, 0 locations in the public plans API | **No.** No H200 plan in the public plans API | https://api.vultr.com/v2/plans-metal , https://api.vultr.com/v2/plans |

Short verdict: four providers let an agent do the whole job by API alone after a human funds the account: RunPod and Vast (H200 now; no MI300X stock), DigitalOcean (MI300X in ATL1 or H200, postpaid, no hard cap), and Hot Aisle (1x MI300X, prepaid, but deletes resources at the minimum balance). TensorWave and Vultr do not offer a usable 1x option.

---

## RunPod

**1. Tools.** `runpodctl` (https://docs.runpod.io/runpodctl/overview, repo https://github.com/runpod/runpodctl), a REST API (https://docs.runpod.io/pods/manage-pods), and a public GraphQL endpoint (https://api.runpod.io/graphql). All read 2026-12-02.

**2. Lifecycle**
- **Create with GPU type and image: yes.** Example: `runpodctl pod create --name … --gpu-id "NVIDIA A40" --image … --container-disk-in-gb 10 --volume-in-gb 100`. Over REST, `POST …/pods` with `gpu.id`, `count`, `disk` and `mounts.persistent.size` (https://docs.runpod.io/pods/manage-pods). The GPU ids are `AMD Instinct MI300X OAM` (192 GB) and `NVIDIA H200` (141 GB, "H200 SXM"); `NVIDIA H200 NVL` (143 GB) also exists (https://docs.runpod.io/references/gpu-types).
- **SSH: yes.** Public keys saved in the account are injected automatically, or set per Pod with the `SSH_PUBLIC_KEY` env var. Full SSH over exposed TCP needs a public IP and port 22; the basic proxied SSH does **not** support SCP/SFTP (https://docs.runpod.io/pods/configuration/use-ssh). `runpodctl ssh` manages keys and connection info (https://docs.runpod.io/runpodctl/overview).
- **Disk of 350 GB or more: yes.** `--volume-in-gb` and `--container-disk-in-gb` are set at create time (https://docs.runpod.io/pods/manage-pods). Storage prices: container disk $0.10/GB/mo; volume $0.10 running and $0.20 idle; network storage $0.07 (<1 TB) (https://www.runpod.io/pricing).
- **File transfer: yes.** `runpodctl send` / `receive`, plus scp/sftp over full SSH. rsync is not mentioned (https://docs.runpod.io/runpodctl/overview, https://docs.runpod.io/pods/configuration/use-ssh).
- **Stop and delete: yes.** `runpodctl pod stop` / `pod delete`, or REST `POST …/action {"action":"stop"}` and `DELETE …/pods/{id}` (https://docs.runpod.io/pods/manage-pods).
- **Balance: yes.** `runpodctl user` returns `clientBalance`, `currentSpendPerHr` and `spendLimit`; `runpodctl billing` shows history (https://docs.runpod.io/runpodctl/reference/runpodctl-user).

**3. Human-only steps.** Create the account and pay. KYC is required before the first crypto payment (https://docs.runpod.io/references/billing-information). The default spend cap is $80/h across all resources. It rises automatically with history, or support can raise it sooner (same page). This is enough for 1x GPU. API key scopes were not checked.

**4. Spend cap.** "When your balance reaches $0, Runpod automatically stops all of your running Pods." Pods with a network volume are stopped and keep their data. Pods without one "are terminated, and their data can't be recovered." No grace period is documented. A low-balance email threshold is optional. Auto-pay (threshold plus amount on a saved card) is opt-in, so leaving it off keeps the prepaid cap hard (https://docs.runpod.io/references/billing-information). Deploying needs a balance that covers at least 1 hour (same page). No built-in auto-terminate flag is documented. The docs suggest `sleep 2h; runpodctl pod stop $RUNPOD_POD_ID &` inside the Pod (https://docs.runpod.io/pods/manage-pods).

**5. Availability now** (public GraphQL `gpuTypes`, no key needed, queried 2026-12-02):
- MI300X: `secureCloud:true`, `communityCloud:false`, `securePrice 2.39`. `lowestPrice(gpuCount:1, secureCloud:true).stockStatus = null` with no price, so I read it as **not in stock** right now.
- H200: stockStatus **`Medium`**, uninterruptable price $5.29 Secure, $3.59 Community. The pricing page agrees: H200 $5.29/h Secure, $3.59/h Community (https://www.runpod.io/pricing). MI300X is not on the pricing page.

**6. Payment.** "As little as $10" to start. Prepaid cards should deposit at least $100 per transaction. Accepted: credit card, crypto (needs KYC), and invoicing for transactions over $5,000 (https://docs.runpod.io/references/billing-information).

## Vast.ai

**1. Tools.** `vastai` CLI and Python SDK (`pip install vastai`), plus a REST API (https://docs.vast.ai/cli/get-started).

**2. Lifecycle**
- **Create: yes.** `vastai search offers 'gpu_name=… num_gpus=1 …'`, then `vastai create instance OFFER_ID --image IMAGE --disk N --ssh --direct` (https://docs.vast.ai/cli/get-started).
- **SSH: yes.** `vastai create ssh-key ~/.ssh/id_ed25519.pub` (register before creating), then `vastai ssh-url ID` (same page).
- **Disk: yes, at creation only.** Size is "fixed at creation" and cannot be resized. The maximum "varies by host machine capacity" (https://docs.vast.ai/documentation/instances/storage/types). Today's 1x H200 offers list 927 GB to 4.6 TB of host disk (public bundle search).
- **File transfer: yes.** `vastai copy local:… ID:…` both ways (https://docs.vast.ai/cli/get-started).
- **Stop and delete: yes.** `vastai stop instance` pauses compute billing, but disk billing continues. `vastai destroy instance` ends all billing (same page).
- **Balance: yes.** `vastai show user` returns the balance (same page).

**3. Human-only steps.** Account, payment, API key. Scoped keys can leave out `billing_write` (credit transfer) and `billing_read` (https://docs.vast.ai/api-reference/permissions). KYC/phone verification: not found.

**4. Spend cap.** At $0, "Your instances are stopped automatically." Storage keeps billing while the balance goes negative. After "a short grace period," instances, volumes and data are scheduled for deletion; the buffer scales with average daily spend. **With a saved card, the card is charged to cover the negative balance**, so a hard cap means not saving a card (pay with crypto, or a Stripe purchase whose card is removed). Whether Stripe purchases always save the card is unclear, since "Before buying credit with Stripe you must add a card!" Autodebit is opt-in. A low-balance email alert exists. Spend limits: not found (https://docs.vast.ai/documentation/reference/billing). No idle autostop was found. A rental's end date stops the instance, and the CLI can run `vastai stop instance $CONTAINER_ID` from inside the instance (https://docs.vast.ai/cli/reference/stop-instance; search result, not fully read).

**5. Availability now** (public `https://console.vast.ai/api/v0/bundles/`, no key, on-demand, rentable, 1 GPU):
- **MI300X: 0 offers.** A query for every GPU with ≥150 GB returned only B200/B300/GB200/GB300 types.
- **H200: 4 offers** ($2.50/h unverified NJ US; $3.95/h verified NJ US; $5.26/h verified Georgia US; $5.47/h Czechia), plus **12 `H200 NVL`** offers.

**6. Payment.** Credit cards through Stripe; crypto through BitPay and Crypto.com (not refundable). Minimum deposit: not found. A card is not required to rent, but the docs recommend one (https://docs.vast.ai/documentation/reference/billing).

## DigitalOcean GPU Droplets

**1. Tools.** `doctl`, API v2 (`POST https://api.digitalocean.com/v2/droplets`), and the `godo` (Go) and `pydo` (Python) clients (https://docs.digitalocean.com/products/amd/how-to/create/, https://docs.digitalocean.com/products/droplets/how-to/gpu/create/).

**2. Lifecycle**
- **Create: yes.** Self-serve slugs `gpu-mi300x1-192gb` and `gpu-h200x1-141gb` (https://docs.digitalocean.com/products/droplets/details/features/).
- **SSH keys: yes.** The create body takes `ssh_keys` by id or fingerprint (https://docs.digitalocean.com/products/droplets/how-to/gpu/create/).
- **Disk: yes, built in.** MI300X 1x and H100/H200 1x come with a 720 GiB NVMe boot disk (persistent) and 5 TiB of scratch (non-persistent) (https://docs.digitalocean.com/products/droplets/details/features/). Block storage volumes are optional. GPU Droplets cannot be resized (https://docs.digitalocean.com/products/droplets/details/limits/).
- **File transfer: yes.** A plain VM over SSH, so scp/rsync work (inferred from standard SSH access; no DO-specific copy tool).
- **Stop and delete: yes.** Delete the droplet. "Powering off a GPU Droplet does not stop billing" (https://docs.digitalocean.com/products/droplets/details/pricing/).
- **Balance: yes.** The API and `doctl` can "retrieve your balance, invoices, and billing history" (https://docs.digitalocean.com/platform/billing/).

**3. Human-only steps**
- **Scoped token.** Minimal set: `droplet:create`, `droplet:read`, `droplet:delete`, `ssh_key:create`, `ssh_key:read`, `sizes:read`, `regions:read`, `image:read`, `actions:read`, `billing:read`. Add `block_storage:create`/`delete` only if a volume is used. The page does not say whether create needs anything beyond `droplet:create`; `droplet:admin` exists (https://docs.digitalocean.com/reference/api/scopes/).
- **Resource limits by trust tier.** Limits cap "the number of Droplets, GPU Droplets, …". Tier 1 has no prepayment; Tiers 2 to 5 need prepayments of $50, $250, $1,000 and $4,000. "A one-time prepayment can increase your trust tier and unlock higher limits immediately." Otherwise a human uses Control Panel → Resource Limits → **Request an increase** (https://docs.digitalocean.com/platform/teams/how-to/view-resource-limits/). **The default GPU Droplet limit for a new team was not found.** Whether it is zero is unclear. Community posts describe GPU limit increase requests waiting on support (https://www.digitalocean.com/community/questions/inquiry-regarding-gpu-droplet-limit-increase-request-ff8b9f77-d179-4fce-b074-51148d28d87a) and new accounts blocked until verification (https://www.digitalocean.com/community/questions/outstanding-verification-ticket). These are anecdotal.
- Multi-node GPU needs support, which does not matter for 1x (https://docs.digitalocean.com/products/droplets/details/limits/).
- New customers may be charged mid-cycle when they create GPU Droplets (https://docs.digitalocean.com/products/droplets/how-to/gpu/create/).

**4. Spend cap. None.** Billing is postpaid monthly, with mid-month charges at the tier's auto-charge amount. Spend Alerts send **email only** at percentage thresholds of a budget. Only Serverless Inference keys can be paused by an alert (https://docs.digitalocean.com/platform/billing/). No idle auto-stop was found. The agent must delete the droplet itself.

**5. Availability.** On-demand self-serve: MI300X in **ATL1**; H200 in **NYC2 and ATL1** (https://docs.digitalocean.com/products/droplets/details/availability/). Live stock is not public, since `GET /v2/sizes` needs a token. Prices: MI300X 1x $2.59/h; H200 1x $4.47/h; billed per second, 60 s minimum (https://docs.digitalocean.com/products/droplets/details/pricing/).

**6. Payment.** Card, crypto wallet, PayPal/Google Pay/Apple Pay, or bank account (https://docs.digitalocean.com/platform/billing/). Minimum deposit: none for Tier 1; prepayment only to raise the tier (see 3).

## AMD Developer Cloud (ADC)

**Operator.** AMD's page sends users to "a third-party cloud website", with pay-as-you-go "via Digital Ocean" (and a separate Vultr link) (https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html). The DO docs say ADC is "built on DigitalOcean infrastructure", and ADC teams are separate from DO teams: "You cannot transfer AMD Developer Cloud resources to any of your DigitalOcean teams" (https://docs.digitalocean.com/products/amd/details/features/, https://docs.digitalocean.com/products/amd/details/limits/). So it is DigitalOcean-run but a separate tenant.

**1. Tools.** The ADC docs on docs.digitalocean.com describe `doctl auth init` with a personal access token, `doctl compute droplet create --size gpu-mi300x1-192gb`, and `POST https://api.digitalocean.com/v2/droplets` (https://docs.digitalocean.com/products/amd/how-to/create/). No separate ADC API was found.

**2. Lifecycle.** **Probably yes**, the same as DO, because the ADC docs give the doctl/API path. Whether an ADC team token works on api.digitalocean.com is unclear, since it is not stated outright. Balance/billing API for ADC credits: not found. 1x size: 720 GB boot plus 5,120 GiB scratch (https://docs.digitalocean.com/products/amd/details/features/).

**3. Human-only steps**
- Create an AMD AI Developer Program account; its credentials sign in to ADC.
- The **free $100 credit is application-based**: "Cloud credit allocation … is determined by AMD in its sole discretion." Credits arrive within 3 business days after approval and expire 30 days after deposit.
- Pay-as-you-go: "Link your credit card on their secure platform."
(All from https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html.)
- Limits: up to eight 1x MI300X droplets, or one 8x, "using an AMD Developer Cloud credit" (https://docs.digitalocean.com/products/amd/details/limits/).

**4. Spend cap.** Credit-based, but behavior at zero credit was **not found**. Pay-as-you-go presumably follows DO's postpaid model (no cap), which is unclear.

**5. Availability.** 1x MI300X is the "Small Configuration" (https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html). Live stock is not public. The DO availability page lists MI300X in ATL1.

**6. Payment.** Credit card (same AMD page). Price: not found on ADC pages. The DO page lists MI300X 1x at $2.59/h.

## Hot Aisle

**1. Tools.** `hotaisle` CLI, Go, installable via apt/dnf/brew (https://github.com/hotaisle/hotaisle-cli). REST API with a Swagger spec at https://admin.hotaisle.app/api/docs/swagger.json (UI https://admin.hotaisle.app/api/docs/). Auth is `Bearer ha_ak_…` API keys. Agents can use `HOTAISLE_API_TOKEN` with `hotaisle --json setup --non-interactive --team …`. There is also a TUI over `ssh admin.hotaisle.app` (https://hotaisle.xyz/quick-start).

**2. Lifecycle** (endpoint list from the Swagger spec)
- **Create: yes.** `GET /teams/{team}/virtual_machines/available/` returns available VM types with pricing. `POST /teams/{team}/virtual_machines/` "Assigns and provisions an available virtual machine matching the specified requirements", with optional cloud-init `user_data_url`. The CLI has `hotaisle offers` and `hotaisle vm available` (https://github.com/hotaisle/hotaisle-cli). Choosing an OS image: not found; the VM ships with "a recent ROCm setup" and Docker/Podman (https://hotaisle.xyz/quick-start).
- **SSH: yes.** `POST /user/ssh_keys/`; `hotaisle ssh-keys add … [--vm]`; `hotaisle ssh --vm` (https://github.com/hotaisle/hotaisle-cli). Provisioning refuses unless a team member has an SSH key (a `force` flag overrides).
- **Disk: fixed and large.** The 1x VM has 12 TB NVMe (https://hotaisle.xyz/pricing). No volume API is needed.
- **File transfer: yes.** A plain SSH VM, so scp/rsync work (inferred).
- **Stop and delete: yes.** `POST …/{vm}/stop`, `DELETE …/{vm}/`. "`vm stop` continues billing; `vm delete` ends it, subject to minimum reservation charges" (https://github.com/hotaisle/hotaisle-cli).
- **Balance: yes.** `GET /teams/{team}/balance/` "Returns the current available balance, estimated runout time, and hourly rate" (Swagger).

**3. Human-only steps.** Sign-in is by email verification code (https://hotaisle.xyz/quick-start). Buying credits: `POST /teams/{team}/purchase-credits/` returns a **Stripe Checkout URL** that a human must pay, with a minimum of 2,000 cents ($20) per the schema (Swagger). KYC: not mentioned. The home page says "Credit card to running compute in under a minute" with no sales contact (https://hotaisle.xyz/).

**4. Spend cap. Yes, but destructive.** Prepaid credits. "Resources and their data are permanently deleted if the balance reaches its minimum." Auto-rebill is optional, has a monthly cap, and "does not protect active resources from minimum-balance deletion" (Swagger, `/teams/{team}/auto-rebill/`). Billing is per minute through Stripe (https://hotaisle.xyz/). Results must be copied off before credits run out. Auto-stop/idle: not found.

**5. Availability.** 1x MI300X VM ("Small") is offered at $2.99/GPU/h, and 8x bare metal at $3.39/GPU/h (https://hotaisle.xyz/pricing). Live availability needs an authenticated `…/virtual_machines/available/` call; there is no public stock page.

**6. Payment.** Stripe. Payment-method types in the schema include `card`, `us_bank_account` and `crypto`; ACH can take up to 4 business days (Swagger). Minimum purchase $20 (Swagger).

## TensorWave

**1. Tools.** No public instance API or CLI was found. The docs cover Slurm cluster access (https://docs.tensorwave.com/).
**2. Lifecycle.** **No.** It is not self-serve.
**3. Human-only steps.** Everything is sales-led: "Talk to Sales", "Book A Call" and "Request POC" (https://tensorwave.com/). FAQ: "We are planning to launch our on-demand GPU rental service soon"; reserved contracts are the documented path (https://docs.tensorwave.com/welcome-to-tensorwave/faq).
**4. Spend cap.** Not applicable.
**5. Availability.** No on-demand 1x. https://tensorwave.com/pricing returned 404.
**6. Payment.** Not found.

## Vultr

**1. Tools.** `vultr-cli` and API v2 (https://api.vultr.com/v2/…). This page's docs are on docs.vultr.com.
**2. Lifecycle.** A generic instance/bare-metal API exists, but **no plan fits**, so it does not apply.
**3. Human-only steps.** Email verification. A payment method is required before any deployment; a card can be linked with a $0.00 deposit, while other methods need "a small deposit" (https://docs.vultr.com/platform/create-an-account). GPU limits and approval for new accounts: not found.
**4. Spend cap.** Not found. The billing docs advise watching the credit balance (https://docs.vultr.com/platform/billing/make-account-payments, from search results).
**5. Availability** (public plans API, no key, 2026-12-02):
- `https://api.vultr.com/v2/plans-metal` lists `vbm-256c-2048gb-8-mi300x-gpu` (**8x MI300X**, $31.92/h) with **0 locations**.
- `https://api.vultr.com/v2/plans` cloud-GPU (`vcg-*`) families are a100, a16, a40, b200, h100, l40s, mi325x and mi355x. There is **no MI300X and no H200**.
- The GPU variants doc lists MI300X/MI325X/MI355X but no 1x/8x detail (https://docs.vultr.com/products/compute/instances/cloud-gpu/explore-gpu-variants). AMD's ADC page also links Vultr as a pay-as-you-go option.
**6. Payment.** Card, PayPal, crypto via BitPay, Alipay, wire, gift codes (https://docs.vultr.com/support/platform/billing/what-payment-methods-do-you-accept, from search results).

## Gaps and caveats
- DO default GPU Droplet limit for a brand-new team: not found. Check the Resource Limits page after the account is created.
- Whether an ADC token works with `api.digitalocean.com`: implied by the ADC docs, not stated.
- RunPod MI300X stock `null` is a snapshot at query time; stock changes hourly. The same applies to the Vast offer counts.
- Hot Aisle's live 1x MI300X availability needs an API token.
- Vast hard cap: a saved card turns the zero-balance stop into a card charge. Whether a Stripe credit purchase necessarily leaves the card saved is unclear.
