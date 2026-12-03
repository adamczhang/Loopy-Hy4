# Autonomy check B: can an agent run a 1x MI300X / 1x H200 job end to end by API?

Desk research from public docs pages, all read 2026-12-02. No sign-ups. "not found" means the page I
read did not say. Prices are quoted from the pages, not from memory. The page fetcher summarised
long pages, so re-check exact prices in the console before committing money.

Job profile: 1x MI300X 192 GB (preferred) or 1x H200 141 GB, 10-60 h, about 350 GB fast disk,
SSH or remote exec, with no human after account setup, payment and an API key.

## Summary table

| Provider | Full lifecycle by API/CLI | 1x MI300X on demand | 1x H200 on demand | Hard spend cap | Human-only steps | Source (read 2026-12-02) |
|---|---|---|---|---|---|---|
| Lambda Cloud API | Mostly yes (launch, terminate, ssh-keys, filesystems); no balance endpoint found | No | No (not on the pricing page) | None found; billed weekly after use | Card/billing setup (details not found) | https://docs.lambda.com/api/cloud , https://lambda.com/pricing |
| Prime Intellect (`prime` CLI + REST) | Yes, including wallet balance by API | No (enum has MI355X, not MI300X) | Yes as a type (`H200_141GB`); stock shown by `prime availability list` | **Prepaid: pods deleted at $0** (data lost) | Top up credits | https://docs.primeintellect.ai/faq.md |
| Hyperbolic (REST v2) | Partly: rent and terminate documented; list, balance and SSH key API not found | No | Yes (1x in us-east-1/us-east-2, "changes hour to hour") | Credits funded by card ($5 to start); behaviour at $0 not found | Email verification, card funding | https://hyperbolic.ai/docs/on-demand/overview.md |
| Thunder Compute (`tnr` + REST) | Yes for create/modify/delete/ssh/scp; balance not found; credit alerts by API | No | No (pricing lists A100, H100) | Prepaid credit and/or card auto-pay; behaviour at $0 not found | Add a payment method in the console | https://www.thundercompute.com/docs/billing.md |
| Modal (Python SDK) | Yes (functions/sandboxes, volumes, `modal volume put`) but **24 h max per run** | No | Yes (`gpu="H200"`) | **Workspace budget and spend limit stop workloads** | Payment method required; Owner/Manager sets budget | https://modal.com/docs/guide/budgets |
| Lightning AI (`lightning_sdk`) | Partly: Studio start/run/stop by SDK; disk size and file transfer API not found | No | Listed on pricing ($4.50/h on one list) | Spending limits only on the Teams plan | **Phone number required**; card for extra credits | https://lightning.ai/pricing |
| Nebius AI Cloud (`nebius` CLI) | Yes (VM create with H200 preset, boot disk size, cloud-init SSH) | No | Yes (`gpu-h200-sxm` `1gpu-16vcpu-200gb`, 4 regions) | **No cap**: postpaid card with thresholds; budgets alert only | Quota increase is a **console form** (admin role); billing profile | https://docs.nebius.com/compute/virtual-machines/types , https://docs.nebius.com/overview/quotas |
| Paperspace (DigitalOcean) | Yes for Paperspace machines (REST + `pspace`) | No | No | Not found | **H100-class machines need a console approval request** | https://docs.digitalocean.com/products/paperspace/machines/how-to/create/ |
| DigitalOcean GPU Droplets (Paperspace's parent) | Yes (`doctl` / API; slug `gpu-mi300x1-192gb`) | **Yes, $2.59/h, ATL1** | **Yes, $4.47/h, NYC2/ATL1** | No cap found; budget spend alerts by email | Not found for single GPU (multi-node needs support) | https://docs.digitalocean.com/products/droplets/details/pricing/ |
| Shadeform (marketplace API) | Yes (types, create, delete, ssh keys, volumes) | Not confirmed (directory page did not list it) | Not confirmed | **Per-instance `auto_delete.spend_threshold` and `date_threshold`** | Billing model not documented | https://docs.shadeform.ai/api-reference/instances/instances-create.md |
| Verda (ex-DataCrunch) | Yes (REST, Python/Go SDK, Verda CLI) | No | **Yes, $7.184/h on demand** (spot $3.592/h) | **Prepaid: usage limited to balance; at $0 instances discontinued, volumes deleted** | Top up (card or SEPA) | https://docs.verda.com/account/billing/pricing-and-billing/ , https://verda.com/pricing |
| Hot Aisle (`hotaisle` CLI + API) | Likely yes (CLI: vm list/start/stop/delete, ssh-keys, offers); create syntax not found | MI300X offered, "start with one GPU"; 1x size not confirmed; price not public | No | Credits bought by checkout; purchase may return `approval_requested:true` | Email login; buying credits may need approval | https://hotaisle.xyz/ , https://github.com/hotaisle/hotaisle-cli |

Best fits for an unattended run, judged from public docs only:
- **1x MI300X:** DigitalOcean GPU Droplet `gpu-mi300x1-192gb` (ATL1) is the only fully public 1x MI300X on-demand offer with a full API that I found. It has no hard cap; the agent itself must enforce a deadline and spend limit. Hot Aisle is the AMD specialist, but its pricing and 1x size need confirming.
- **1x H200 with a hard cap:** Prime Intellect (prepaid wallet, balance readable by API) and Verda (prepaid, usage limited to balance). Both delete data at $0, so the agent must copy results off before the balance runs out. Shadeform's per-instance `spend_threshold` auto-delete is a hard cap per instance.
- **Modal:** usable only if the job checkpoints and restarts every 24 h or less (a single function or sandbox run is capped at 24 h). Workspace spend limits give a real stop.

---

## 1. Lambda (Cloud API)

1. **API:** Lambda Cloud API, base `https://cloud.lambda.com/api/v1`; docs https://docs.lambda.com/api/cloud (the old docs.lambda.ai URL redirects there). Rate limit: about 1 request/s, and launch is limited to 1 per 12 s (same page). No official CLI found.
2. **Lifecycle:**
   - Create instance with chosen type: yes. `POST instance-operations/launch` with `region_name`, `instance_type_name`, `ssh_key_names` (community examples via search; the official page was truncated before the Instances section, so the field names are **unclear** from official docs). https://docs.lambda.com/api/cloud
   - SSH key injection: yes, via `ssh_key_names` (same caveat).
   - Disk ≥350 GB: yes. Root volume size is fixed per type (1x H100 PCIe: 1 TiB); filesystems are created by `POST /api/v1/filesystems` (name and region, no size parameter); filesystems hold up to 8 EB, 10 TB in us-south-1. https://docs.lambda.com/public-cloud/on-demand/
   - File transfer: SSH/scp (standard; no API).
   - Stop/delete: terminate yes (`instance-operations/terminate`); filesystem delete yes. No stop/pause found.
   - Balance/spend by API: **not found**.
3. **Human-only:** card and billing setup (exact requirements not found on the billing page). KYC: not found. Quota: not found.
4. **Spend cap:** **none found.** Postpaid: "You receive weekly invoices for the previous week's usage." https://docs.lambda.com/public-cloud/billing/ No budgets or auto-stop found.
5. **Availability:** the pricing page's 1x on-demand list is B200 $7.99, GH200 $2.59, H100 SXM $4.89, H100 PCIe $3.79, A100 $1.99. **No 1x H200, no MI300X.** https://lambda.com/pricing
6. **Deposit/payment:** not found.

## 2. Prime Intellect (`prime` CLI / REST API)

1. **CLI:** `prime` (`uv tool install prime` or `pip install prime`; `prime login` or `prime config set-api-key`). https://docs.primeintellect.ai/cli-reference/introduction.md . REST: https://docs.primeintellect.ai/api-reference/introduction.md
2. **Lifecycle:**
   - Create: yes. `POST` create pod with `gpuType` (enum includes `H200_141GB`, `H200_96GB`, `MI355X_288GB`; **no MI300X**), `gpuCount`, `socket`, `provider.type` (e.g. runpod, primecompute, nebius), `diskSize`, `image`, `sshKeyId`, `maxPrice`. https://docs.primeintellect.ai/api-reference/pods/create-pod.md . CLI: `prime pods create --gpu-type ... --gpu-count ... --disk-size <GB>` https://docs.primeintellect.ai/cli-reference/provision-gpu.md
   - SSH key: yes, upload by API (https://docs.primeintellect.ai/api-reference/ssh-keys/upload-ssh-key.md); `prime pods ssh <id>`.
   - Disk ≥350 GB: yes as a parameter (`--disk-size`; valid range depends on the offer, shown by the CLI). Persistent disks API: https://docs.primeintellect.ai/api-reference/disks/create-disk.md
   - File transfer: over SSH (no dedicated API found).
   - Delete: yes, `prime pods terminate <id>` and delete-pod API. https://docs.primeintellect.ai/api-reference/pods/delete-pod.md
   - Balance by API: **yes**, `GET /api/v1/billing/wallet` returns `balance_usd` and recent billing rows. https://docs.primeintellect.ai/api-reference/billing/wallet-balance-+-most-recent-billing-rows.md
3. **Human-only:** create the account, add credits, create the API key. KYC: not found. API key scopes: not found (separate API keys page not read).
4. **Spend cap:** **prepaid credits**, "deducted every minute while the Pod is active"; "If your credits run out, your Pods will be automatically deleted" (data lost). Auto-top-up exists (do not enable it if you want a hard cap). No idle auto-shutdown or spend-limit setting found. https://docs.primeintellect.ai/faq.md
5. **Availability:** H200 is a supported type; live stock comes from `prime availability list` (https://docs.primeintellect.ai/cli-reference/check-gpu-availability.md). The public pricing page returned 404. MI300X: no.
6. **Deposit:** minimum not found; "standard payment methods" in USD (FAQ).

## 3. Hyperbolic (on-demand REST API)

1. **API:** `https://api.hyperbolic.ai/v2/on-demand/rentals`; Go SDK https://github.com/HyperbolicLabs/hyperbolic-go ; docs https://hyperbolic.ai/docs/on-demand/overview.md . CLI: not found.
2. **Lifecycle:**
   - Create: yes, `POST /v2/on-demand/rentals` with `rentalType` (virtual-machine/bare-metal), `gpuType`, `gpuCount`. https://hyperbolic.ai/docs/on-demand/quickstart.md
   - SSH key: added in account settings or chosen at launch; an API for adding keys was **not found** (unclear).
   - Disk ≥350 GB: **unclear**. "Persistent storage volumes are available in select regions"; sizes not stated.
   - File transfer: SSH (root access).
   - Delete: yes, `POST /v2/on-demand/rentals/terminate` with `rentalId`.
   - List/balance by API: **not found**.
3. **Human-only:** sign-up, email verification link, card funding through Stripe; API key creation not explained. KYC: not mentioned.
4. **Spend cap:** credits added by card ("fund the account with $5.00 or more to start", overview page). Behaviour at zero balance: **not found**. Failed instances are not charged. No budget or auto-stop found.
5. **Availability:** H100, H200, B200, B300, RTX Pro 6000; single-GPU H200 in us-east-1 and us-east-2; "availability changes hour to hour". MI300X: not mentioned. https://hyperbolic.ai/docs/on-demand/overview.md
6. **Deposit:** $5.00 or more to start; credit card.

## 4. Thunder Compute (`tnr` CLI / REST API)

1. **CLI and API:** CLI docs https://www.thundercompute.com/docs/cli/quickstart.md ; REST with OpenAPI at https://api.thundercompute.com:8443/openapi.json ; bearer token. An MCP server also exists.
2. **Lifecycle:**
   - Create: yes, `POST /instances/create` with `gpu_type`, `num_gpus`, `disk_size_gb`, `cpu_cores`, `template`, `public_key`. https://www.thundercompute.com/docs/api-reference/instances/create-instance.md
   - SSH key: yes (`public_key` field; otherwise a generated key is returned once).
   - Disk ≥350 GB: yes. Persistent disk 100-4000 GB depending on GPU count; it can grow but not shrink. https://www.thundercompute.com/docs/technical-specs.md
   - File transfer: yes, CLI file transfers. https://www.thundercompute.com/docs/cli/operations/file-transfers.md
   - Delete: yes. https://www.thundercompute.com/docs/api-reference/instances/delete-instance.md
   - Balance: **not found**. Credit alerts can be set, read and deleted by API (https://www.thundercompute.com/docs/api-reference/billing/set-credit-alert.md).
3. **Human-only:** add a payment method in the console (https://www.thundercompute.com/docs). Quotas exist (https://www.thundercompute.com/docs/quotas.md; increase process not read). KYC: not found.
4. **Spend cap:** prepaid credit ("does not expire") and/or card auto-pay, credit used first; "threshold charges" to "prevent runaway bills". Behaviour at $0 or on failed payment: **not found**. No user spend cap found. https://www.thundercompute.com/docs/billing.md
5. **Availability:** pricing lists A6000 $0.35/h, L40 $0.79/h, A100 80GB $1.09/h, H100 SXM $3.20/h. **No H200, no MI300X.** https://www.thundercompute.com/pricing
6. **Deposit:** minimum not stated.

## 5. Modal (Python SDK: functions, sandboxes, volumes)

1. **SDK:** `modal` Python SDK and CLI; docs https://modal.com/docs/guide
2. **Lifecycle:**
   - Create with GPU: yes, `gpu="H200"` (SXM). H100 requests may be upgraded to H200 unless `H100!`. https://modal.com/docs/guide/gpu
   - Exec: yes, `Sandbox.create(...)` then `sb.exec(...)`; GPU sandboxes need `runtime="gvisor"`. https://modal.com/docs/guide/sandboxes
   - **Run length: max timeout 24 h** for functions ("between 1 second and 24 hours", default 300 s) https://modal.com/docs/guide/timeouts , and 24 h for sandboxes (for longer runs, snapshot the filesystem and restore in a new sandbox) https://modal.com/docs/guide/sandboxes . **A 10 h job fits; a 60 h job needs checkpoint and restart every 24 h or less.**
   - Disk / 287 GB model: Volumes v2 have no file-count limit and a 1 TiB per-file limit; no total-size limit stated; designed for up to 2.5 GB/s (not guaranteed). Upload with `modal volume put` or `batch_upload()`. https://modal.com/docs/guide/volumes . A **287 GB model appears to fit** (no stated cap), but it is not explicitly confirmed.
   - Stop/delete: by SDK (standard); not separately checked.
   - Balance/spend by API: **not found**.
3. **Human-only:** "you must have a payment method on file in order to use Modal" https://modal.com/docs/guide/billing ; only Workspace Owners/Managers can set budgets (done in the Usage & Billing page; API not found).
4. **Spend cap:** **yes.** Workspace budget (monthly usage cap) and a spend limit (monthly out-of-pocket cap): "When the spend limit is reached, Modal stops workloads that would incur additional out-of-pocket charges." The maximum budget you can set depends on prior successful charges. https://modal.com/docs/guide/budgets . Function or sandbox timeouts act as an automatic stop.
5. **Availability:** H200 yes, $0.001386/s (about $4.99/h by my arithmetic); no AMD. Starter includes "$30 of compute ... per month". https://modal.com/pricing
6. **Deposit:** no deposit stated; payment method required; auto-charged at thresholds.

## 6. Lightning AI (Studios SDK)

1. **SDK:** `lightning_sdk` (PyPI `lightning-sdk`), https://github.com/lightning-ai/sdk ; auth `LIGHTNING_USER_ID` + `LIGHTNING_API_KEY` or `lightning login` (search summary of PyPI/README). No official REST spec (an unofficial one exists).
2. **Lifecycle:**
   - Create/start with machine: yes, `Studio(..., create_ok=True)`, `studio.start(Machine.X)`, `switch_machine`. The H200 enum name is **unclear** (README shows only `Machine.CPU`).
   - Exec: yes, `studio.run("...")`.
   - Disk ≥350 GB: **not found**.
   - File transfer: **not found** in the README.
   - Stop: yes, `studio.stop()`. Delete: sandbox delete shown; Studio delete not confirmed.
   - Balance by API: **not found**.
3. **Human-only:** "Phone number is required to prevent abuse"; a card is needed for the extra 25 credits. https://lightning.ai/pricing
4. **Spend cap:** credit-based. Spending limits and "real-time cost controls" are listed only under the Teams plan ($140/mo per user). Free plan: pay-as-you-go, limits not stated. Auto-sleep: not found (the page returned 404).
5. **Availability:** H200 141 GB listed at $4.50/h on one list (other lists show different prices); no MI300X. https://lightning.ai/pricing
6. **Deposit:** 5 free credits on registration, 25 more after adding a card; credits expire after 12 months.

## 7. Nebius AI Cloud (`nebius` CLI)

1. **CLI:** `nebius`; VM docs https://docs.nebius.com/compute/virtual-machines/manage
2. **Lifecycle:**
   - Create: yes, `nebius compute instance create --resources-platform gpu-h200-sxm --resources-preset 1gpu-16vcpu-200gb ...` (same page).
   - SSH key: yes, through `--cloud-init-user-data` (the user cannot be `root` or `admin`).
   - Disk ≥350 GB: yes, `--boot-disk-managed-disk-size-gibibytes` up to 30,720 GiB (network_ssd).
   - File transfer: SSH/scp.
   - Stop/delete: on the lifecycle page (https://docs.nebius.com/compute/virtual-machines/lifecycle.md, not read); assumed yes, **unclear**.
   - Balance by API: **not found**.
3. **Human-only:** billing profile (individual: card + billing details; company: tax/VAT ID). Phone/KYC: not mentioned. https://docs.nebius.com/signup-billing/sign-up.md . **Quota increases are a web-console form** (Administration → Limits → Quotas, admin role only; no CLI method). Default-tier H200 quota is 8 GPUs in eu-north1, eu-west1 and us-central1 (0 in eu-north2), so 1x H200 **should not need an increase**. https://docs.nebius.com/overview/quotas , https://docs.nebius.com/compute/resources/quotas-limits . The free trial was reported suspended since 2026-07-13 (search summary of https://docs.nebius.com/signup-billing/free-trial).
4. **Spend cap:** **none.** Postpaid card with automatic threshold charges; budgets send alerts only; a failed charge may suspend the account. https://docs.nebius.com/signup-billing/payments/threshold.md
5. **Availability:** 1x H200 preset in eu-north1, eu-north2, eu-west1, us-central1 (capacity varies by project). No MI300X. https://docs.nebius.com/compute/virtual-machines/types
6. **Deposit:** the sign-up page says Nebius charges $25 and adds it to the balance (stated for company card payment); card or bank transfer.

## 8. Paperspace (DigitalOcean), plus DigitalOcean GPU Droplets

**Paperspace machines**
1. **API:** `POST https://api.paperspace.com/v1/machines` (`machineType`, `templateId`, `diskSize`, `region`); CLI `pspace`. https://docs.digitalocean.com/products/paperspace/machines/how-to/create/
2. Lifecycle: create and disk size by API yes; delete is presumably by API but not checked; balance not found.
3. **Human-only:** "If you choose any high-end machines, such as NVIDIA H100, you need to request for approval" (console REQUEST MACHINE TYPE).
4. Spend cap: not found. Billed hourly; storage bills until destroyed. https://docs.digitalocean.com/products/paperspace/pricing/
5. Availability: H100 $5.95/h; **no H200, no MI300X**.

**DigitalOcean GPU Droplets** (the useful DigitalOcean product)
1. **API/CLI:** DigitalOcean API and `doctl compute droplet create --size gpu-mi300x1-192gb` (search summary of https://docs.digitalocean.com/products/amd/how-to/create/).
2. Lifecycle: create/destroy by API yes (standard Droplet API); SSH keys by API (standard); disk: boot/scratch sizes **not read**, so ≥350 GB is **unclear**; balance by API/doctl is mentioned ("retrieve your balance, invoices, and billing history") https://docs.digitalocean.com/platform/billing/
3. Human-only: none found for single GPU; multi-node needs support. A community thread reports the MI300X slug returning empty regions in the API (search result https://www.digitalocean.com/community/questions/gpu-mi300x1-192gb-droplet-size-has-empty-regions), so availability may be account-limited.
4. Spend cap: **none found**; budget spend alerts by email; billing continues while a Droplet is powered off until destroyed.
5. **Availability:** on-demand **MI300X $2.59/h, H200 $4.47/h** (also MI325X $3.80/h, H100 $4.41/h), per-second billing. https://docs.digitalocean.com/products/droplets/details/pricing/ . Regions: H200 in NYC2 and ATL1; MI300X in ATL1. https://docs.digitalocean.com/products/droplets/details/gpu-availability/
6. Payment: credit/debit card, PayPal, crypto wallet, bank account, and others. https://docs.digitalocean.com/platform/billing/

## 9. Shadeform (marketplace API)

1. **API/CLI/MCP:** REST plus CLI and MCP on the same account. https://docs.shadeform.ai/getting-started/introduction ; endpoints listed at https://docs.shadeform.ai/llms.txt
2. **Lifecycle:** instance types, create, info and delete; SSH keys add/list/default; volume create (one volume per instance); `launch_configuration` runs a startup script or Docker container. Yes for all. Balance endpoint: **not found**. https://docs.shadeform.ai/api-reference/instances/instances-create.md
3. Human-only: not documented; billing goes through Shadeform at the provider's rate; invoicing on request. https://docs.shadeform.ai/getting-started/faq.md
4. **Spend cap:** **yes, per instance**: `auto_delete.spend_threshold` ("Delete the instance once its spend reaches this amount") and `auto_delete.date_threshold`; `alert` thresholds send email. Account-level cap: not found.
5. Availability: the directory page did not show listings to the fetcher; **not confirmed**. Query `GET /v1/instances/types` after signup.
6. Deposit/payment: not found.

## 10. Verda (formerly DataCrunch)

1. **API/SDK/CLI:** REST https://api.verda.com/v1/docs ; Python SDK https://github.com/verda-cloud/sdk-python ; Go SDK; Verda CLI https://docs.verda.com/developer-tools/verda-cli/
2. Lifecycle: create/delete instances, SSH keys, block volumes (attach and resize) all documented (https://docs.verda.com/). Balance endpoint: **not found** on the index (check the API reference).
3. Human-only: top-up. KYC: not mentioned.
4. **Spend cap:** **prepaid**: "your usage is limited to your available balance"; "If your balance reaches zero, your instances will be discontinued and your volumes (data) will be deleted" (restorable within 96 h). Auto top-up is optional; low-balance warning under 48 h of runtime. https://docs.verda.com/account/billing/pricing-and-billing/
5. **Availability:** 1x H200 on demand **$7.184/h**, spot $3.592/h; no MI300X. https://verda.com/pricing
6. Deposit: no card minimum stated; bank invoice top-ups at least 10,000 EUR/USD; card, auto top-up, SEPA.

## 11. Hot Aisle (AMD MI300X specialist)

1. **CLI/API:** `hotaisle` CLI (https://github.com/hotaisle/hotaisle-cli), token `HOTAISLE_API_TOKEN`; API reference https://admin.hotaisle.app/api/docs/ (JavaScript-rendered, unreadable by the fetcher).
2. Lifecycle: `vm list`, `vm start`, `vm stop` (keeps billing), `vm delete` ("ends it, subject to minimum reservation charges"), `ssh-keys add`, `vm available` and `offers` for sizes. Create syntax **not found**. Balance command not found. https://github.com/hotaisle/hotaisle-cli
3. Human-only: email-code login; `team purchase-credits` returns checkout details or `approval_requested:true` when payment approval is needed. https://hotaisle.xyz/quick-start
4. Spend cap: credits bought from the account balance page; Stripe usage billing "down to the minute"; behaviour at $0 **not found**. https://hotaisle.xyz/
5. Availability: MI300X and MI355X; "Start with one GPU for one minute"; **no public price**; the CLI README example shows 8x MI300X.
6. Deposit: not stated.

## Not covered

Crusoe, Oracle OCI, TensorDock, Massed Compute, Voltage Park and Genesis Cloud were not researched (limit of three extra providers). OCI and other hyperscalers usually need a GPU quota request.
