# GPU rental prices for a Hy4-flash loop-adapter pilot

All prices were read on **2026-12-02** from public pages, with no login. Prices are in $ per GPU-hour, on demand,
unless the row says otherwise. "nf" means not found on the page. No number here comes from memory.

## Single GPU, one card (what a pilot needs)

| Provider | GPU | $/GPU-h | Tier | Min GPUs | Billing | Disk (price) | Egress | URL |
|---|---|---|---|---|---|---|---|---|
| **Vast.ai** (marketplace, live API) | H200 141 GB | **3.95 min / 4.61 median / 6.19 max** (5 offers; verified hosts 3.95-4.94) | on demand | 1 | per second | host-set, median $0.20/GB-mo | host-set, median $3.85/TB | console.vast.ai/api/v0/bundles (public search) |
| Vast.ai | H200 NVL 141 GB | **3.48 min / 4.00 median / 7.85 max** (10 offers, 9 verified) | on demand | 1 | per second | median $0.46/GB-mo | median $3.91/TB | same |
| Vast.ai | B200 180 GB | 7.50 min / 7.50 median / 11.89 max (5) | on demand | 1 | per second | median $0.19/GB-mo | ~$3.7/TB | same |
| Vast.ai | H100 SXM 80 GB | 1.74-2.16 (2 offers) | on demand | 1 | per second | $0.20/GB-mo | ~$3.9/TB | same |
| Vast.ai | RTX PRO 6000 WS 96 GB | 1.00 min / 1.47 median / 2.40 max (31) | on demand | 1 | per second | median $0.27/GB-mo | ~$3.9/TB | same |
| Vast.ai | RTX PRO 6000 Server 96 GB | 1.16 / 1.63 / 2.67 (24) | on demand | 1 | per second | $0.20/GB-mo | ~$3.9/TB | same |
| Vast.ai | A100 SXM4 80 GB | 0.39 / 0.80 / 1.60 (35) | on demand | 1 | per second | $0.20/GB-mo | ~$3.9/TB | same |
| Vast.ai | MI300X | no offers | | | | | | same |
| **RunPod Community** | H200 141 GB | **3.59** | on demand (no spot) | 1 | per second | container $0.10/GB-mo; volume $0.10 running, $0.20 idle; network $0.07 (<1 TB) | nf | https://www.runpod.io/pricing |
| RunPod Secure | H200 141 GB | 5.29 | on demand | 1 | per second | same | nf | same |
| RunPod Community / Secure | B200 | 5.98 / 8.99 | on demand | 1 | per second | same | nf | same |
| RunPod Community / Secure | H100 SXM 80 GB | 2.69 / 4.39 | on demand | 1 | per second | same | nf | same |
| RunPod Community / Secure | H100 PCIe 80 GB | 1.99 / 2.89 | on demand | 1 | per second | same | nf | same |
| RunPod Community / Secure | RTX PRO 6000 96 GB | 1.69 / 2.69 | on demand | 1 | per second | same | nf | same |
| RunPod Community / Secure | A100 80 GB SXM | 1.39 / 2.19 | on demand | 1 | per second | same | nf | same |
| RunPod | MI300X | nf | | | | | | same |
| **DigitalOcean** GPU Droplets | **MI300X 192 GB** | **2.59** (12-mo reserved 1.91) | on demand | **1 or 8** | per second, 5-min minimum | **included**: 720 GiB boot + 5 TiB scratch NVMe; 240 GiB RAM, 20 vCPU | 15,000 GiB transfer included | https://www.digitalocean.com/pricing/gpu-droplets |
| DigitalOcean | MI325X 256 GB | 3.80 (reserved 2.88) | on demand | 1 or 8 | same | 720 GiB + 5 TiB included | 15,000 GiB incl. | same |
| DigitalOcean | H200 141 GB | 4.47 (reserved 3.40) | on demand | 1 or 8 | same | 720 GiB + 5 TiB included; 240 GiB RAM, 24 vCPU | 15,000 GiB incl. | same |
| DigitalOcean | H100 80 GB | 4.41 (reserved 3.26) | on demand | 1 or 8 | same | included | included | same |
| DigitalOcean | MI355X / MI350X | spot 4.50 / 3.00 | spot | nf | same | nf | nf | same |
| **Hot Aisle** | MI300X 192 GB (VM) | **2.99** | on demand | 1 (VMs of 1, 2, 4) | per minute | 12 TB NVMe included | nf | https://hotaisle.xyz/pricing |
| Hot Aisle | MI300X (8x bare metal) | 3.39 | on demand | 8 | per minute | 122 TB NVMe included | nf | same |
| Hyperbolic | H200 141 GB | from 4.49; 1-GPU VM 4.92 | on demand, hourly | 1 | hourly | per GB-hour, rate nf | nf | https://app.hyperbolic.ai/gpus |
| Hyperbolic | H100 80 GB | from 3.49 (1-GPU VM) | on demand | 1 | hourly | nf | nf | same |
| Hyperbolic | RTX PRO 6000 96 GB | from 2.09 | on demand | 1 | hourly | nf | nf | same |
| Hyperbolic | B200 | sold out | | | | | | same |
| Prime Intellect | H200 141 GB | 5.48 | on demand | 1 | hourly | nf | nf | https://www.primeintellect.ai/compute |
| Prime Intellect | H100 80 GB | 3.50 | on demand | 1 | hourly | nf | nf | same |
| Modal | H200 | 4.99 ($0.001386/s) | on demand | nf | per second | $0.09/GiB-mo, 1 TiB/mo free | $0.04/GiB, 1 TiB/mo free (Starter) | https://modal.com/pricing |
| Modal | B200 / H100 / RTX PRO 6000 / A100 80 GB | 7.49 / 4.29 / 3.39 / 2.69 | on demand | nf | per second | same | same | same |
| Lambda | H100 SXM | 4.89 (1x), 4.59 (8x) | on demand | 1 | nf | nf | nf | https://lambda.com/pricing |
| Lambda | B200 | 7.99 (1x), 7.69 (8x) | on demand | 1 | nf | nf | nf | same |
| Lambda | H100 PCIe / A100 80 GB | 3.79 (1x) / 3.19 (8x) | on demand | | nf | nf | nf | same |
| Lambda | H200, MI300X, RTX PRO 6000 | not listed | | | | | | same |
| Lightning AI | H200 / H100 / RTX PRO 6000 / B200 | 4.50 / 5.45 / 4.64 / 9.86 (page tables unlabeled; treat as uncertain) | on demand | | nf | nf | nf | https://lightning.ai/pricing |
| Nebius | H200 / H100 / B200 / RTX PRO 6000 | 5.40 / 4.50 / 8.50 / 1.80 (spot "from" 0.79-0.99, a dynamic floor) | on demand / spot | not stated | nf | block SSD $0.053/GiB-mo | free (object egress $0.015/GiB) | https://nebius.com/prices |
| Together | H200 / B200 / H100 | 5.99 / 9.29 / 3.99 cluster on demand; preemptible 3.00 / 4.65 / 2.00 | cluster | nf | nf | shared FS $0.16/GiB-mo | nf | https://www.together.ai/pricing |
| TensorDock | any | pricing page 404; H100 page (search snippet) shows $2.25/GPU-h with **8x minimum**; H200 nf | | 8 | | | | https://tensordock.com/gpu-h100 |
| TensorWave | MI300X/MI325X/MI355X | no public price (pricing page 404; site lists the GPUs) | | | | | | https://tensorwave.com/ |
| Vultr | any | page returned 403 to the fetcher; nf | | | | | | https://www.vultr.com/pricing/ |
| Crusoe | H200/H100/B200/MI300X | "Contact sales" per GPU page | | | | | free egress (FAQ) | https://crusoe.ai/cloud/pricing |

## 8-GPU nodes only

| Provider | GPU | Node $/h | $/GPU-h | Spot $/GPU-h | Notes | URL |
|---|---|---|---|---|---|---|
| CoreWeave | H200 | 65.12 | 8.14 | 2.96 (23.68/node) | 8x only; egress free; storage $0.07/GB-mo | https://www.coreweave.com/pricing |
| CoreWeave | B200 | 115.04 | 14.38 | 5.01 | 8x only | same |
| CoreWeave | H100 | 64.56 | 8.07 | 2.78 | 8x only | same |
| CoreWeave | RTX PRO 6000 | 39.20 | 4.90 | 1.55 | 8x only | same |
| CoreWeave | A100 80 GB | 33.92 | 4.24 | 1.38 | 8x only | same |
| RunPod clusters | H200 / B200 / H100 / A100 | nf (per-GPU listed) | 6.35 / 9.59 / 4.79 / 2.15 | none | instant clusters | https://www.runpod.io/pricing |
| Hot Aisle | MI300X | 27.12 (8 x 3.39) | 3.39 | none | bare metal | https://hotaisle.xyz/pricing |

An 8-GPU node costs $23.68/h at the cheapest (CoreWeave H200 spot). That is 4 hours for $100, so nodes do not fit
this budget.

## Free credits seen on pricing pages

- **AMD Developer Cloud:** "AMD AI Developer Program members receive a complimentary **$100** in AMD Developer Cloud
  credits". The credits expire **30 days** after deposit. They go to "qualified developers who apply". The small
  configuration is **1x MI300X 192 GB**, 20 vCPU, 240 GB RAM, 720 GB boot NVMe and 5 TB scratch NVMe. The page does
  not show the cloud's own hourly rate. Its pay-as-you-go route goes through DigitalOcean ($2.59/h) or Vultr.
  https://www.amd.com/en/developer/resources/cloud-access/amd-developer-cloud.html
- **Vast.ai** sponsored alesha-pro's Looped-Qwen3.8-Flash-Next with "a `$500` H200 compute grant" (model card line
  191, https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next). Vast's pricing page links a "Startup Program"
  but gives no terms.
- **Modal:** $30/month free on the Starter plan. Academics can get "up to $10k" (application).
- **Hyperbolic:** a $1 credit for phone verification and a $5 minimum deposit. **DigitalOcean:** a generic $5 credit.
- None on RunPod or Lambda.

## Reference point

Jason Titus's loopedqwen-next logs show self-funded pods at $5.29-5.38/h (H200) and $8.78/h (2x H100), with a total
project spend of $148.08 (https://github.com/jasontitus/loopedqwen-next, `docs/PROGRESS_2026-11-30.md`).

## Caveats

- Vast.ai numbers are a live snapshot of single-GPU, rentable, on-demand offers. They come from the public search
  API, called with no key, at about the time of writing. The offer count is small (5-10 H200s), so a given price
  may be gone within hours. Hosts set their own disk, egress and bandwidth (the H200 hosts' median download was
  about 9 Gbit/s).
- RunPod Community prices come from the page's structured data; the visible grid shows Secure prices.
- Modal $/h figures are the published per-second rate x 3600.
