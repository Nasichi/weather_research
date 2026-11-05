# AI Weather Forecasting: State of the Art & Options (Nov 2026)

*Compiled 2026-11-05 for this project. The field moves fast, so check versions, links and licences before you rely on them. Where a number comes from a vendor or is my own estimate, it is marked as such.*

---

## TL;DR

- **AI weather models are now in operational use at the big centres.** ECMWF's **AIFS** has run since Feb 2025 (v2 since May 2026). NOAA's **AIGFS / AIGEFS / HGEFS** went live in Dec 2025 and are based on GraphCast. DWD's **AICON** became fully operational in Mar 2026 and is built on Anemoi. The best research system right now, Google's **WeatherNext 3** (Sep 2026), beats physics-based forecasts on most standard metrics and reads raw satellite observations directly.
- **You can't train a frontier global model (0.25°, ~1 M grid points × ~80 channels) on one consumer GPU.** That takes thousands of GPU-days and tens of TB of data. Most of the surrounding ecosystem is open, though: data, model weights, archived AI forecasts, and research niches where a small compute budget is still competitive.
- **Your machine:** Ryzen 5 5600X (12 threads), 31 GB RAM, **AMD RX 6800-series GPU with 16 GB VRAM (ROCm, not CUDA)**, and only **~50 GB of free disk**. Disk is the tightest limit. The second is that most weather-AI code assumes NVIDIA/CUDA.
- **Directions that suit your setup, most feasible first:**
  1. **Point forecasts for specific places via ML post-processing.** Learn to correct and blend existing NWP and AI forecasts using station observations. A CPU is enough, and this is a realistic way for an individual to *beat* the raw global models at a chosen location.
  2. **Use and compare existing AI forecasts.** Sources: AIFS open data, NOAA's AI-forecast archive on AWS, WeatherNext on request. Run the small open models locally.
  3. **Train your own small global model at coarse resolution** on 5.625° or 1.5° ERA5 from WeatherBench 2. Very good for learning. Competitive 1.5° models (ArchesWeather) were trained in a few GPU-days.
  4. **Radar precipitation nowcasting (0–6 h)** over a regional domain using DWD radar. Start with a pysteps baseline, then move to deep generative models. Fits well in 16 GB.

---

## 1. Your hardware in context

| Resource | You have | What it means |
|---|---|---|
| GPU | AMD Radeon RX 6800 / 6800 XT / 6900 XT (Navi 21, `gfx1030`), **16 GB** | More VRAM than most consumer cards. **No CUDA**: PyTorch works through ROCm. JAX on consumer AMD is unreliable, so the JAX models (GraphCast, GenCast, NeuralGCM) are realistically CPU- or cloud-only for you. NVIDIA's Earth2Studio/PhysicsNeMo assumes CUDA; I found no documented ROCm support. |
| GPU throughput (my rough estimate) | ~20 TFLOPS FP32, ~40 TFLOPS FP16, no matrix cores | For mixed-precision training, very roughly ⅓–½ of a V100 and an order of magnitude below an A100. A "~9 V100-day" model like ArchesWeather would take **weeks** here. A 5.625° toy model trains in hours. |
| RAM | 31 GB | Fine for coarse-resolution training and for loading one 0.25° global state (~1 M points × 80 channels ≈ 0.3 GB fp32). Tight for CPU inference of large 0.25° models. |
| CPU | 6C/12T Zen 3 | Plenty for gradient boosting, post-processing, data wrangling, pysteps. |
| **Disk** | **~50 GB free (95 % full)** | **The main limit.** Full-resolution ERA5 cannot be stored locally. Stream subsets from cloud Zarr, stay at coarse resolution, or add an external drive (2–4 TB is cheap and would open up 1.5° work). |

**ROCm notes for gfx1030:** The RX 6800 consumer cards are not officially on AMD's list. The same chip *is* supported as the Radeon PRO W6800 / V620, so gfx1030 binaries exist, including PyTorch wheels from AMD's repo (`repo.amd.com/rocm/whl/gfx1030/`). The usual workaround is `HSA_OVERRIDE_GFX_VERSION=10.3.0`. Reports are mixed, so the first practical step is to check that `torch.cuda.is_available()` returns True with a ROCm build.

**Cheap compute when local isn't enough:** Kaggle and Colab have free GPU tiers (the GraphCast and GenCast demo notebooks are built for Colab). Rented 24–80 GB NVIDIA GPUs (vast.ai, RunPod, Lambda, …) cost roughly $0.5–2/h. That works well for one-off runs of large models, so you don't need to buy hardware for occasional big inference jobs.

---

## 2. Forecasting landscape

### 2.1 The pipeline, in short

```
observations ──► data assimilation ──► initial state ("analysis") ──► model rolls forward in time ──► post-processing ──► forecast products
(satellite,       (4D-Var, EnKF…)       e.g. ERA5 = reanalysis           physics (IFS, GFS, ICON)        (MOS, EMOS, ML)     (station/point,
 radar, stations,                                                          or AI emulator                                     maps, warnings)
 radiosondes…)
```

- **Physics-based NWP** solves the atmospheric equations on supercomputers. Main global models: ECMWF IFS (~9 km), NOAA GFS (~13 km), DWD ICON (~13 km global, ICON-EU ~6.5 km, ICON-D2 2.1 km over Germany).
- **First-generation AI models** (2022–24) replaced only the "roll forward" step. They learn the transition *state(t) → state(t+6h)* from about 40 years of ERA5 reanalysis and then roll out autoregressively. They still depend on physics-based data assimilation for their initial state.
- **The current frontier** also replaces data assimilation (models trained end-to-end from observations) and post-processing (models trained directly against station data).

### 2.2 AI models in operational use

| System | Who | Status | Details |
|---|---|---|---|
| **AIFS Single v2 / AIFS ENS v2** | ECMWF | Deterministic operational since 25 Feb 2025, ensemble since Jul 2025, both v2 since 12 May 2026 | Graph-transformer built with the open **Anemoi** framework. **Weights on Hugging Face (CC BY 4.0)**. **All AIFS output parameters are in open data.** Running AIFS Single at N320 is said to need about a 24 GB GPU. |
| **AIGFS / AIGEFS / HGEFS** | NOAA | Operational 17 Dec 2025 | GraphCast fine-tuned on NOAA's GDAS analyses. AIGFS uses ~0.3 % of GFS compute. AIGEFS (31 members) adds 18–24 h of skill over GEFS. HGEFS is a 62-member hybrid "grand ensemble" (31 physics + 31 AI). Known weakness: tropical-cyclone intensity. |
| **AICON** | DWD | Technical operation Sep 2025, fully operational Mar 2026 | Anemoi-based GNN on ICON's native icosahedral grid (~13 km), 13 levels. Competitive with ICON for surface variables in the short to medium range, and less "flip-flop" between runs. Known issue: spurious coastal precipitation at long lead times. |

**Takeaway:** **Anemoi** has become the shared open framework for European weather services (ECMWF, DWD, MET Norway and others). Any regional or national model work in Europe will probably end up there.

### 2.3 Major research and industry global models

| Model | Org (year) | Type | Resolution | Weights | Notes |
|---|---|---|---|---|---|
| **GraphCast** | Google DeepMind (2023, *Science*) | Deterministic GNN | 0.25° / **1° "small"** | Yes, **CC BY-NC-SA** (non-commercial) | The landmark model; NOAA's operational AI models build on it. JAX. |
| **GenCast** | Google DeepMind (Dec 2024, *Nature*) | Diffusion ensemble | 0.25° / **1° "mini"** | Yes, CC BY-NC-SA | Beat the ECMWF ENS on 97 % of targets. Slow to sample. JAX. |
| **WeatherNext 2 (FGN)** | Google (Nov 2025) | CRPS-trained generative ensemble | 0.25° | **No** | Noise injected into the network; trained only on marginals but produces coherent joint fields. 8× faster than GenCast. |
| **WeatherNext 3** | Google (Sep 2026) | Ensemble, ingests hourly satellite data, trained toward station targets | Key variables down to ~5 km, hourly | **No** (data available on request, see §3.2) | Reported as the most accurate in head-to-head comparisons, including against NWS and ECMWF. Rain is said to be 60 % better than WN2. |
| **Pangu-Weather** | Huawei (2023, *Nature*) | 3D Swin transformer | 0.25° | Yes (ONNX, ~1.1 GB per lead-time model) | Easy to run through ONNX Runtime, including on CPU. Widely used as a baseline. |
| **FuXi / FengWu** | Fudan / Shanghai AI Lab | Transformers | 0.25° | Partially | Strong Chinese models; FuXi-S2S covers subseasonal ranges. |
| **FourCastNet 3** | NVIDIA (Jul 2025) | Spherical neural operator, single-step ensemble | 0.25° | **Yes, Apache-2.0** (711 M params) | 8–60× faster than diffusion ensembles (authors' claim). Training code in `NVIDIA/makani`. |
| **Earth-2: Atlas / StormScope / HealDA** | NVIDIA (Jan 2026) | Medium-range (15 d, 70+ variables) / km-scale 0–6 h nowcasting from satellite + radar / AI data assimilation | — | Atlas and StormScope open (commercial use allowed). HealDA announced for later in 2026 | Also **CorrDiff** (diffusion downscaling). All CUDA-first through Earth2Studio. |
| **Aurora / Aurora 1.5** | Microsoft (2025 *Nature*; 1.5 in Jul 2026) | 1.3 B-param "foundation model", fine-tunable | 0.25° (0.1° variants) | **Yes, code + weights** | Fine-tuned for air quality, ocean waves and cyclones. 1.5 adds 22 variables, hourly steps and ensembles. PyTorch, so in principle it runs on ROCm. |
| **NeuralGCM** | Google (2024, *Nature*) | Hybrid: differentiable dynamical core + learned physics | 0.7°–2.8° | Yes | Stable for climate-length runs. JAX. |
| **ArchesWeather / ArchesWeatherGen** | INRIA (2024–25) | Efficient transformer / flow matching | **1.5°** | Yes (`INRIA/geoarches`) | **Built for academic compute**: ~9 V100-days, <1 TB of data, competitive with IFS HRES at day 1. Complete open pipeline. |
| **ACE2** | Ai2 | Climate emulator (SFNO) | ~1° | Yes (`ai2cm/ace`) | Trains and runs on a single GPU. Climate rather than weather. |
| **Commercial** | WindBorne WeatherMesh-6, Jua EPT-2, Envision Tianji, … | — | — | No | Claims to beat ECMWF come from the vendors themselves and are usually narrow (specific variables or ranges). |

### 2.4 Trends

1. **From deterministic forecasts to ensembles.** Deterministic MSE-trained models blur at long lead times. Three approaches replace them: diffusion (GenCast; accurate but slow), **CRPS-trained ensembles** (AIFS ENS, FGN/WeatherNext 2, FourCastNet 3; cheaper), and flow matching (ArchesWeatherGen). CRPS training is the most attractive option on a small budget.
2. **End-to-end from observations.** Aardvark Weather (*Nature*, Mar 2025) and ECMWF's GraphDOP skip reanalysis and physics-based data assimilation altogether. WeatherNext 3, WeatherMesh-6 and NVIDIA HealDA push in the same direction. One analysis credits much of WeatherMesh-6's advantage to *fresher observations* rather than a better model.
3. **Higher resolution and regional models:** stretched grids (Anemoi), limited-area GNNs (**Neural-LAM**: MEPS and DANRA 2.5 km Nordic data), and diffusion downscaling (CorrDiff).
4. **Hybrid physics + AI**, such as NeuralGCM and NOAA's hybrid HGEFS ensemble.
5. **More critical evaluation.** WeatherBench 2 is now powered by **WeatherBench-X**, which also handles station and satellite truth. Brightband's **Extreme Weather Bench** scores high-impact events. **RealBench** (May 2026 preprint) argues that **strong ERA5 scores don't guarantee operational skill**: the biggest gaps appear against stations and on extremes. Recurring weak spots across models: smoothing at long lead times, tropical-cyclone intensity, extremes, and fine-scale precipitation.

### 2.5 Areas beyond global medium-range forecasting

- **Nowcasting (0–6 h, mostly precipitation).** The strong classical baseline is **pysteps** (optical-flow extrapolation plus the STEPS stochastic ensemble). Deep-learning milestones: DGMR (DeepMind 2021), MetNet-3 (Google 2023), NowcastNet (*Nature* 2023). Current research uses diffusion and flow matching (FlowCast at ICLR 2026, DuoCast, StormDiT) and fuses satellite with radar. NVIDIA StormScope is open. **This area suits limited hardware:** the domains are regional, the inputs are 2D, and training data is open.
- **Statistical / ML post-processing.** Forecast agencies routinely run a "last mile" that corrects model bias and calibrates uncertainty for specific points, such as DWD MOSMIX, EMOS, distributional regression networks, and more recently GNN, transformer and flow-matching post-processors. Benchmarks: **EUPPBench** (ECMWF forecasts + European stations) and **CIENS** (DWD, 2025). **This runs on a CPU and gives a large practical gain.**
- **Downscaling:** CorrDiff and other diffusion models that map 25 km fields to km scale.
- **Subseasonal-to-seasonal (S2S):** ECMWF's **AI Weather Quest** is a weekly real-time forecasting competition for weeks 3–6. Its extended phase starts around Nov 2026 and is **open to anyone**. It needs only coarse data, which makes it a good target for limited compute.
- **Climate emulation:** ACE2, NeuralGCM, NVIDIA cBottle.

---

## 3. Public data

### 3.1 Reanalysis (training data for nearly all AI models)

| Dataset | Specs | Access | Notes |
|---|---|---|---|
| **ERA5** | 0.25°, hourly, 1940–present, 37 pressure levels | Copernicus CDS API (free account; `cdsapi` / `earthkit`) | The standard training data. About 5 PB in total. |
| **ARCO-ERA5** | ERA5 as analysis-ready Zarr | Google Cloud, anonymous access | **Lets you stream subsets lazily with xarray instead of downloading everything.** Important given your disk. |
| **WeatherBench 2 ERA5** | Pre-regridded: **64×32 (5.625°)**, 240×121 (1.5°), 1440×721 (0.25°); 6-hourly, 13 levels | `gs://weatherbench2/datasets/era5/…` (anonymous) | **The obvious starting point for training your own model.** Also contains archived forecasts from IFS HRES/ENS, GraphCast, Pangu and others for comparison. |
| **ERA5 time series** | Selected single-level variables at points, 1940–present | CDS dataset `reanalysis-era5-single-levels-timeseries` (Mar 2025) | Fast point extraction, suited to station-level work. |
| ERA5-Land / CERRA | 0.1° land / 5.5 km European regional reanalysis | CDS | For higher-resolution regional work. |

**Disk estimates** (my own: 5 variables × 13 levels + 4 surface variables = 69 channels, 6-hourly, 1979–2022, float32):

| Resolution | Grid points | Approx. size | On your disk? |
|---|---|---|---|
| 5.625° (64×32) | 2,048 | **~36 GB** (subset variables or years, or use fp16, to get under ~10 GB) | ✅ with care |
| 1.5° (240×121) | 29,040 | **~515 GB** | ❌ needs an external drive |
| 0.25° (1440×721) | 1,038,240 | **~18 TB** | ❌ |

### 3.2 Forecast data, real-time and archived

| Source | Contents | Access / retention |
|---|---|---|
| **ECMWF Open Data** | IFS + **AIFS** (all AIFS parameters), 0.25° | Free under CC BY 4.0, rolling window of the last ~12 runs (2–3 days). Hosted by ECMWF, AWS, GCP and Azure. Python client `ecmwf-opendata`. ECMWF's whole real-time catalogue is moving to CC BY with no data cost, but delivery and service charges still apply. |
| **NOAA (NODD)** | GFS, GEFS, HRRR (3 km, US), plus experimental GraphCastGFS and FourCastNetGFS | AWS / GCP / Azure, **long archives**, no account needed. The `herbie` tool makes downloading easy. |
| **DWD Open Data** (`opendata.dwd.de`) | ICON global, ICON-EU, **ICON-D2 (2.1 km)**, AICON; GRIB2 | Free, no login, but only about the last 24 h are kept. To build an archive you have to collect it yourself. |
| **NOAA AI archive** (`s3://noaa-oar-mlwp-data`) | **FourCastNetv2-small, Pangu, GraphCast (and Aurora)** forecasts started from GFS/IFS analyses; 2020/2022 to present, twice daily, netCDF | Anonymous access, no usage restrictions. MetPy has a `MLWPArchive` helper. **Lets you study AI forecasts without running the models.** |
| **Google WeatherNext (2 and 3)** | 64-member ensemble (Cloud Storage, Zarr, including upper air) and surface statistics (BigQuery / Earth Engine, 0.1° / 0.05°) | Free request form, approval in about 5–7 days. Historical data is CC BY 4.0. |
| **Open-Meteo API** | Historical Weather (ERA5, ERA5-Land, IFS analysis); **Historical Forecast**; **Previous Runs** (each model at fixed lead times of 1–7 days, from 2024); Single Runs | Free for non-commercial use up to ~10k calls/day. **The fastest way to build a forecast-vs-observation training set without storing GRIB files.** |

### 3.3 Observations (ground truth)

- **DWD Climate Data Center** (`opendata.dwd.de/climate_environment/CDC/`): hundreds of German stations, 10-minute to daily resolution, decades of history. The Python library **`wetterdienst`** covers observations and MOSMIX point forecasts. **Bright Sky** (`brightsky.dev`) offers the same data as a simple JSON API.
- **Meteostat** (global station data, easy API), **NOAA GHCN-Daily / GHCNh** (global hourly; successor to ISD).
- **Radar:** DWD radar composites (RADOLAN / RV products) on DWD open data; NEXRAD on AWS.
- **Satellite:** GOES-East/West on AWS; Meteosat through the EUMETSAT Data Store.
- **Benchmark datasets:** EUPPBench and CIENS (post-processing), SEVIR (US storm nowcasting), WEATHER-10K (global stations, used by RealBench).

---

## 4. Tools

| Purpose | Tools |
|---|---|
| Data handling | `xarray`, `zarr`, `dask`, `cfgrib`/`eccodes`, **`earthkit`** (ECMWF), `herbie`, `ecmwf-opendata`, `cdsapi`, `wetterdienst`, `MetPy`, `cartopy` |
| Model frameworks | **Anemoi** (`anemoi-datasets/-models/-training/-inference`, PyTorch), `INRIA/geoarches` (ArchesWeather), `mllam/neural-lam` (regional), `microsoft/aurora`, `ai2cm/ace`, `google-deepmind/graphcast` (JAX), `NVIDIA/earth2studio` + PhysicsNeMo (CUDA-first) |
| Nowcasting | **`pysteps`** |
| Evaluation | `weatherbench2`, **`weatherbench-x`**, Extreme Weather Bench (`brightbandtech`), `scoringrules` / `properscoring` (CRPS etc.) |
| Classical ML | `lightgbm` / `xgboost`, PyTorch (ROCm build) |

---

## 5. What's feasible on your machine

| Activity | Local? | Notes |
|---|---|---|
| Download and analyse station data and point forecasts | ✅ easy | Tiny data volumes. |
| ML post-processing (GBMs, distributional NNs, small transformers) | ✅ easy | CPU is fine; the GPU speeds up NN variants. |
| Analyse archived AI forecasts (NOAA bucket, WeatherNext, WB2) | ✅ | Stream and subset; don't mirror whole archives. |
| Pangu-Weather inference | ⚠️ probably | ONNX on CPU is slow and memory-hungry but people do it. GPU use through ONNX Runtime on AMD is uncertain. |
| GraphCast-small / GenCast-mini (1°) inference | ⚠️ CPU or cloud | JAX on RDNA2 is unreliable. CPU is possible but slow. Colab is easiest. |
| Aurora / FourCastNet 3 / AIFS inference at 0.25° | ⚠️ borderline | PyTorch so ROCm can work in principle, but VRAM (AIFS ~24 GB) and CUDA-only kernels may get in the way. **Downloading their open-data output is simpler.** |
| Train your own model at 5.625° | ✅ | Hours to a day per experiment. Very good for learning. |
| Train at 1.5° (ArchesWeather-scale) | ⚠️ | Needs ~0.5 TB of disk plus weeks of GPU time, or rented GPUs. |
| Fine-tune a pretrained model (e.g. Aurora) on a small region or variable | ⚠️ | Possible at reduced resolution or with LoRA-style methods. Experimental on ROCm. |
| Radar nowcasting over a regional domain | ✅ | 2D fields over a cropped domain (e.g. 256×256 px) fit 16 GB comfortably. |
| Regional LAM (Neural-LAM) at coarse resolution | ⚠️ | Feasible on a small domain; data preparation is the hard part. |
| Training at 0.25° global, or running large ensembles | ❌ | Cloud or HPC only. |

---

## 6. Project directions

### A. Point forecasting: "beat the global models for my location" ⭐ recommended first
- **What:** For one or more stations, learn a mapping from {IFS, ICON, GFS, AIFS, … forecasts + time of day + season + recent observations} to the observed temperature, wind, precipitation and so on. Make it probabilistic by predicting quantiles or a distribution, and score it with CRPS.
- **Data:** station history from DWD (`wetterdienst`) or Meteostat, and forecast history from the Open-Meteo Previous Runs / Historical Forecast APIs. Start an ECMWF/DWD open-data collector now, because a real-time archive only grows from the day you start it.
- **Compute:** CPU only. Data sizes are in MB.
- **Why:** This is how operational MOS works, and it reliably improves on raw model output locally. It also builds the data, evaluation and verification foundation that every other direction needs.

### B. Using and comparing existing AI models
- **What:** Verify AIFS, GraphCast, Pangu, FourCastNet and WeatherNext against physics models and stations, over your region or on extreme events. Their outputs can also serve as features for direction A.
- **Data:** NOAA MLWP bucket, ECMWF open data, WeatherNext (on request), WeatherBench 2.
- **Compute:** Minimal, because nothing has to be run.

### C. Training your own global model at coarse resolution
- **What:** Reproduce a Keisler-style GNN, an SFNO, or a small ArchesWeather on 5.625° WeatherBench 2 data, then compare deterministic MSE training with CRPS-trained ensembles. Score with WeatherBench-X.
- **Compute:** Local at 5.625°. At 1.5° you need an external disk and either patience or rented GPUs.
- **Why:** You learn the core methods of the field first-hand. At coarse resolution, architecture comparisons are still meaningful research.

### D. Radar precipitation nowcasting
- **What:** Start with a pysteps extrapolation baseline, then a U-Net or ConvLSTM, then a diffusion or flow-matching model on DWD radar composites over a regional crop.
- **Compute:** Fits 16 GB well.
- **Why:** You can see results immediately and judge them against what actually happens, the domain is small enough to be tractable, and it is an active research area.

### E. Advanced / later
- Regional LAM with Neural-LAM or Anemoi on a small domain; diffusion downscaling of ERA5 to km scale; taking part in the AI Weather Quest (S2S, coarse data, real-time leaderboard); fine-tuning Aurora.

---

## 7. Suggested plan

1. **Environment:** Set up a `uv` project with PyTorch ROCm (gfx1030 wheels), xarray, zarr, earthkit, wetterdienst and lightgbm. **Check GPU detection** and free up disk space or add an external drive.
2. **Data pipeline and baselines (direction A + B):** Pick 1–3 locations. Download station observations and multi-model forecast history. Score the raw models (IFS, ICON, GFS, AIFS) by lead time using MAE, RMSE and CRPS. In parallel, start a daily open-data collector.
3. **First ML model:** LightGBM post-processing, then a distributional/quantile NN. Measure the improvement over the best raw model.
4. **Choose the AI track:** direction C (global, 5.625°) or direction D (nowcasting), depending on whether you are more interested in large-scale dynamics or local rain.

---

## Open questions / not verified

- Minimum VRAM for AIFS v2, Aurora 1.5 and FourCastNet 3 inference on 16 GB, and whether they run on ROCm. Needs a hands-on test.
- Whether the Aardvark / GraphDOP code is public. I couldn't confirm it.
- NVIDIA HealDA release status (announced for later in 2026).
- Performance claims for WeatherNext 3, Aurora 1.5 and the commercial models come mostly from their developers or press coverage.

---

## Sources

**Operational AI models**
- [ECMWF open data](https://ecmwf.int/en/forecasts/datasets/open-data) · [ECMWF open data: IFS & AIFS (Confluence)](https://confluence.ecmwf.int/spaces/DAC/pages/272310539/ECMWF+open+data+real-time+forecasts+from+IFS+and+AIFS) · [ECMWF fully open data status](https://www.ecmwf.int/node/29328) · [AIFS machine-learning data](https://www.ecmwf.int/en/forecasts/datasets/aifs-machine-learning-data)
- [First AIFS model weights are open](https://www.ecmwf.int/node/29246) · [AIFS Single on Hugging Face](https://huggingface.co/ecmwf/aifs-single-1.0/blob/main/README.md) · [AIFS ENS 1.0](https://huggingface.co/ecmwf/aifs-ens-1.0) · [Anemoi slides (ECMWF)](https://events.ecmwf.int/event/548/attachments/3745/6347/Anemoi.pdf) · [Run AIFS yourself (HF blog)](https://huggingface.co/blog/hugging-science/run-aifs-yourself)
- [NOAA deploys AI-driven global models (HPCwire)](https://www.hpcwire.com/aiwire/2025/12/17/noaa-deploys-new-generation-of-ai-driven-global-weather-models/) · [Fox Weather](https://foxweather.com/weather-news/noaa-3-new-ai-driven-global-forecasting-models)
- [AICON paper (arXiv 2608.24651)](https://arxiv.org/pdf/2608.24651) · [DWD HPC workshop slides](https://events.ecmwf.int/event/464/contributions/5252/attachments/3223/5514/HPC-WS_Prill.pdf)

**Research and industry models**
- [WeatherNext 2 (Google blog)](https://blog.google/technology/google-deepmind/weathernext-2/) · [WeatherNext 3 (TechCrunch)](https://techcrunch.com/2026/09/03/googles-latest-ai-weather-model-gives-you-no-excuse-to-forget-your-umbrella/) · [WeatherNext data access](https://developers.google.com/weathernext/guides/access-forecast)
- [GraphCast / GenCast repo](https://cdn.jsdelivr.net/gh/google-deepmind/graphcast@main/README.md) · [graphcast_small (HF)](https://huggingface.co/shermansiu/dm_graphcast_small/blob/refs%2Fpr%2F1/README.md)
- [NVIDIA Earth-2 launch: HealDA, Atlas, StormScope](https://research.nvidia.com/labs/climate/post/2026.01.26-amslaunch-healda-atlas-stormscope) · [SiliconANGLE coverage](https://siliconangle.com/2026/01/26/nvidia-launches-earth-2-open-ai-weather-forecast-models-tools/) · [FourCastNet 3 paper](https://arxiv.org/html/2507.12144v2) · [FourCastNet 3 weights](https://huggingface.co/nvidia/fourcastnet3/blob/main/README.md) · [NVIDIA FCN3 blog](https://developer.nvidia.com/blog/fourcastnet-3-enables-fast-and-accurate-large-ensemble-weather-forecasting-with-scalable-geometric-ml/)
- [Aurora 1.5 (Microsoft Research)](https://www.microsoft.com/en-us/research/?p=1173946) · [Next phase of Aurora (Microsoft)](https://blogs.microsoft.com/on-the-issues/2025/11/13/the-next-phase-of-aurora-open-and-collaborative-ai-for-weather-and-climate-forecasting/)
- [ArchesWeather paper](https://arxiv.org/abs/2405.14527) · [Pangu-Weather (fork with README)](https://github.com/snowpalm/Pangu-Weather/blob/main/README.md) · [Earth2Studio Pangu](https://nvidia.github.io/earth2studio/main/modules/generated/models/px/Pangu24/)
- [Ai2 Climate Emulator](https://allenai.org/blog/ai2-climate-emulator) · [New applications of ACE2](https://allenai.org/blog/new-applications-of-ace2)
- [GraphDOP (arXiv)](https://arxiv.org/html/2412.15687v1) · [Aardvark Weather coverage (AIwire)](https://aiwire.net/2025/03/25/fully-ai-driven-system-signals-a-new-era-in-weather-forecasting)
- [Envision Tianji / AI Weather Quest (press release)](https://www.manilatimes.net/2026/10/30/tmt-newswire/pr-newswire/envisions-tianji-weather-foundation-model-tops-ecmwfs-ai-weather-quest-setting-a-new-global-benchmark-for-physics-ai-forecasting/2458275) · [WeatherMesh-6 analysis (blog)](https://blog.pebblous.ai/blog/ai-weather-data-freshness/en/) · [Jua EPT-2 (vendor)](https://jua.ai/articles/best-ai-weather-models-2026/)
- [WP-MIP intercomparison (arXiv)](https://arxiv.org/pdf/2604.16643) · [AI vs physics comparative study (arXiv)](https://arxiv.org/pdf/2606.02508)

**Evaluation**
- [WeatherBench 2](https://research.google/pubs/pub52593) · [WeatherBench 2 evaluation docs](https://weatherbench2.readthedocs.io/en/latest/evaluation.html) · [WeatherBench-X](https://weatherbench-x.readthedocs.io/en/latest/) · [Extreme Weather Bench](https://arxiv.org/pdf/2605.01126) · [RealBench](https://arxiv.org/abs/2605.24945)

**Regional, nowcasting, post-processing, S2S**
- [Neural-LAM](https://github.com/mllam/neural-lam) · [Neural-LAM paper](https://pdf.arxiv.org/pdf/2309.17370)
- [FlowCast (ICLR 2026)](https://slideslive.com/39058726/flowcast-advancing-precipitation-nowcasting-with-conditional-flow-matching) · [DuoCast](https://arxiv.org/html/2412.01091v4) · [StormDiT](https://www.arxiv.org/pdf/2601.20342) · [MAG-Net](https://arxiv.org/html/2604.02818v1)
- [GNN post-processing on EUPPBench](https://arxiv.org/pdf/2407.11050) · [CIENS dataset (DWD)](https://arxiv.org/pdf/2508.03845) · [Transformer post-processing](https://arxiv.org/pdf/2412.13957) · [FMAP flow-matching post-processing](https://arxiv.org/abs/2504.03463v1)
- [AI Weather Quest 2026 (ECMWF blog)](https://www.ecmwf.int/en/about/media-centre/science-blog/2026/ai-weather-quest-2026) · [AI Weather Quest site](https://aiweatherquest.ecmwf.int/)

**Data access**
- [NOAA AIWP reforecasts (AWS registry)](https://registry.opendata.aws/aiwp/) · [noaa-oar-mlwp-data README](https://noaa-oar-mlwp-data.s3.amazonaws.com/README.txt) · [MetPy MLWPArchive](https://unidata.github.io/MetPy/dev/api/generated/metpy.remote.MLWPArchive.html) · [FourCastNetGFS (AWS)](https://registry.opendata.aws/noaa-nws-fourcastnetgfs/)
- [Open-Meteo](https://open-meteo.com/) · [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api) · [Open-Meteo Historical Forecast API](https://open-meteo.com/en/docs/historical-forecast-api)
- [ERA5 time series (CDS)](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels-timeseries) · [earthkit time-series tutorial](https://earthkit.readthedocs.io/en/latest/tutorials/time-series-solutions.html) · [ARCO-ERA5](https://github-redirect.dependabot.com/google-research/arco-era5) · [Earth2Studio WB2 ERA5 64×32](https://nvidia.github.io/earth2studio/modules/generated/data/earth2studio.data.WB2ERA5_32x64.html)
- [DWD ICON data loading (pycontrails)](https://py.contrails.org/notebooks/ICON.html) · [wetterdienst](https://pypi.python.org/project/wetterdienst/0.17.0/) · [Bright Sky](https://www.pypi.org/project/brightsky)

**Hardware**
- [ROCm GPU detection fixes (2026)](https://insiderllm.com/guides/rocm-not-detecting-gpu-amd-fix/) · [ROCm environment baseline (Datawhale)](https://datawhalechina.github.io/hello-rocm/00-environment/) · [HSA override guide](https://localaimaster.com/blog/rocm-unsupported-gpu-hsa-override) · [PhysicsNeMo getting started (CUDA)](https://docs.nvidia.com/deeplearning/modulus/getting-started/index.html)
