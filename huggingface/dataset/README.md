---
pretty_name: Jitterbug TSLP RTT Dataset
language:
  - en
tags:
  - time-series
  - network-measurement
  - internet-measurement
  - congestion
  - latency
  - rtt
  - jitter
  - change-point-detection
size_categories:
  - 1M<n<10M
license: cc-by-4.0
configs:
  - config_name: rtt
    default: true
    data_files:
      - split: train
        path: rtt.parquet
  - config_name: series
    data_files:
      - split: train
        path: series.parquet
  - config_name: labels
    data_files:
      - split: train
        path: labels.parquet
---

# Jitterbug TSLP RTT Dataset

Raw round-trip time (RTT) measurements across 115 interdomain link windows, collected
with Time Series Latency Probes (TSLP,
[SIGCOMM 2018 paper](https://doi.org/10.1145/3230543.3230549)), with daily congestion
labels. It accompanies
[*Jitterbug: A New Framework for Jitter-Based Congestion Inference*](https://estcarisimo.github.io/assets/pdf/papers/2022-pam-jitterbug.pdf)
(PAM 2022).

The dataset was regenerated from the same TSLP source as the paper's data and covers more
than its evaluation set. Whether it includes every series of that set was not verified.

| | Paper | This dataset |
|---|---:|---:|
| Vantage points | 13 | 20 |
| Far-side networks | 18 | 20 |
| Far-side addresses | 49 | 71 |
| RTT samples | 1.7M | 2.28M |
| Period | 2017 to 2020 | January 2017 to May 2021 |

| | |
|---|---|
| RTT samples | 2,277,227 |
| Series (link + time window) | 115 |
| Time span | 2017-01-09 to 2021-05-08 (UTC) |
| Window length | 15 days for 108 series; 12 to 284 days for the other 7 |
| Samples per series | 1,615 to 180,283 (median 11,967) |
| Daily labels | 2,362, covering all 115 series |

## What is in a series

Each series holds the RTT samples from one vantage point to the far side of one
interdomain link. A TSLP probe is sent
toward a destination beyond the link and elicits a reply from the far-side router; one
link is usually probed through several destinations (median 3 per series, up to 78).
Samples are not evenly spaced.

Nothing has been aggregated or filtered: one row is one probe reply.

## Files

### `rtt.parquet` (config `rtt`, default)

One row per RTT sample, sorted by `series_id`, then `epoch`. Zstandard-compressed.

| Column | Type | Description |
|---|---|---|
| `series_id` | string | Series identifier, `s001` to `s115`. |
| `epoch` | int64 | Sample time, Unix seconds, UTC. |
| `rtt_ms` | float64 | Round-trip time to the far side of the link, in milliseconds. |
| `near_id` | string | Opaque id of the near-side router interface the probe crossed. |
| `destination_id` | string | Opaque id of the probe destination. |

Sample (the first rows of series `s106`):

| `series_id` | `epoch` | `rtt_ms` | `near_id` | `destination_id` |
|---|---:|---:|---|---|
| s106 | 1512172810 | 63.86 | r009 | d0223 |
| s106 | 1512172810 | 66.52 | r009 | d0564 |
| s106 | 1512172810 | 72.09 | r009 | d0565 |
| s106 | 1512172820 | 85.2 | r093 | d0087 |
| s106 | 1512172820 | 89.08 | r093 | d0504 |

### `series.parquet` (config `series`)

One row per series.

| Column | Description |
|---|---|
| `series_id` | Series identifier. |
| `monitor_id` | Opaque id of the vantage point (20 distinct). |
| `neighbor_id` | Opaque id of the network on the far side of the link (20 distinct). |
| `far_id` | Opaque id of the far-side router interface (71 distinct). |
| `start_epoch`, `end_epoch` | Requested window, Unix seconds, UTC. |
| `start_utc` | `start_epoch` as ISO 8601. |
| `days` | Window length in days. |
| `n_samples` | Rows in `rtt.parquet` for this series. |
| `first_epoch`, `last_epoch` | Time of the first and last sample. |
| `n_near`, `n_destinations` | Distinct near-side interfaces and destinations. |
| `rtt_min_ms`, `rtt_median_ms` | Minimum and median RTT of the series. |

Sample:

| `series_id` | `monitor_id` | `neighbor_id` | `far_id` | `start_epoch` | `end_epoch` | `start_utc` | `days` | `n_samples` | `first_epoch` | `last_epoch` | `n_near` | `n_destinations` | `rtt_min_ms` | `rtt_median_ms` |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s104 | m03 | n18 | f004 | 1488412800 | 1489708799 | 2017-03-02T00:00:00Z | 15 | 89746 | 1488412846 | 1489571004 | 12 | 62 | 10.81 | 20.11 |
| s105 | m02 | n03 | f021 | 1603065600 | 1604361599 | 2020-10-19T00:00:00Z | 15 | 6871 | 1603065785 | 1604361485 | 2 | 3 | 52.71 | 70.09 |
| s106 | m12 | n18 | f064 | 1512172800 | 1513468799 | 2017-12-02T00:00:00Z | 15 | 47163 | 1512172810 | 1513468623 | 4 | 14 | 6.62 | 12.27 |
| s107 | m20 | n12 | f046 | 1619222400 | 1620518399 | 2021-04-24T00:00:00Z | 15 | 5232 | 1619222530 | 1620518229 | 2 | 6 | 38.54 | 56.59 |
| s108 | m06 | n02 | f031 | 1512000000 | 1513295999 | 2017-11-30T00:00:00Z | 15 | 20990 | 1512000036 | 1513295738 | 4 | 16 | 11.98 | 18.64 |

The same link can appear in more than one series with different windows; those series
share `monitor_id`, `neighbor_id` and `far_id`.

### `labels.parquet` (config `labels`)

One row per series and UTC day: the day-level congestion assertion that the TSLP
pipeline produced for that link, following the method of Dhamdhere et al.,
[*Inferring Persistent Interdomain Congestion*](https://doi.org/10.1145/3230543.3230549)
(SIGCOMM 2018).

| Column | Type | Description |
|---|---|---|
| `series_id` | string | Series identifier; joins to `rtt.parquet` and `series.parquet`. |
| `day_utc` | string | Day, `YYYY-MM-DD`. |
| `congested_intervals` | int16 | Number of 15-minute intervals of the day, out of 96, with elevated far-side latency. The label says how many, not which ones. |
| `assertion` | string | The pipeline's verdict for the day (below). |

| `assertion` | Meaning | Days |
|---|---|---|
| `congestion` | Congestion on the link. | 923 |
| `uncorrelated` | Latency elevation that the pipeline did not attribute to the link. | 504 |
| `no_congestion` | No sustained elevation of far-side latency. | 472 |
| `error` | The pipeline could not classify the day. | 224 |
| `insufficient_samples` | Too few intervals of the day had valid measurements. | 182 |
| `near_side_congestion` | Near-side and far-side latency rise together, so the elevation starts before the link. | 57 |

Sample (the first days of series `s106`):

| `series_id` | `day_utc` | `congested_intervals` | `assertion` |
|---|---|---:|---|
| s106 | 2017-12-02 | 27 | congestion |
| s106 | 2017-12-03 | 28 | congestion |
| s106 | 2017-12-04 | 22 | congestion |
| s106 | 2017-12-05 | 20 | congestion |
| s106 | 2017-12-06 | 21 | congestion |

1,146 of the 2,362 labeled days, in 94 series, have `congested_intervals > 0`. The two
columns do not always agree: `congested_intervals` can be above zero on a day whose
`assertion` is not `congestion`, and 14 `congestion` days have a count of zero.

## Usage

```python
from datasets import load_dataset

rtt = load_dataset("estcarisimo/jitterbug-tslp-rtt", "rtt", split="train").to_pandas()
one = rtt[rtt.series_id == "s106"]

# 15-minute minimum RTT, the signal Jitterbug runs change point detection on
min_rtt = one.groupby(one.epoch // 900 * 900).rtt_ms.min()
```

With [Jitterbug](https://github.com/estcarisimo/jitterbug)
(`pip install "jitterbug-inference[parquet]"`):

```bash
jitterbug analyze rtt.parquet --rtt-column rtt_ms --series series_id=s106 --output s106.json
jitterbug analyze rtt.parquet --rtt-column rtt_ms --group-by series_id --output all.json
```

Series `s106` is the example bundled with Jitterbug
(`examples/network_analysis/data/raw.csv`). The timestamps here are the correct UTC
times; the bundled file is 28,800 s (8 h) earlier.

## Anonymization

The files do not name the networks that host the vantage points or the networks on the
other side of the links.

- Vantage point names, IP addresses (near side, far side, destinations) and AS numbers
  are replaced by opaque ids, assigned at random. The mapping is not published.
- Ids are consistent across the dataset, so series that share a vantage point, a
  neighbor, a link or a destination can still be related to each other.
- RTT values and timestamps are unmodified.

This removes direct identifiers; it is not a guarantee of anonymity. Because RTT values
and timestamps are unmodified, someone with access to the original measurements could
match a series to its link. Please do not attempt to re-identify the networks.

## Limitations

- The links were chosen by hand while developing Jitterbug (cases with visible
  congestion, route changes, or no visible jitter signal). They are not a representative
  sample of interdomain links.
- Only the far side of each link is included; near-side RTTs are not.
- The labels are the output of another inference method, not ground truth.
- Sampling is irregular and has gaps.
- Labels and samples do not cover exactly the same days. 160 labeled days have no RTT
  samples (155 of them are `insufficient_samples`), and 16 days with samples, in 7 series,
  have no label.
- Six of those 160 labels (`s023`, `s027`, `s064`, `s092`, `s098` and `s100`) are for the
  day that starts at the instant the series window ends.

## Acknowledgments

Thanks to David D. Clark (MIT) for curating this dataset, and the larger collection it
is drawn from, over many years, with manual inspection of each of the labels the
pipeline produced.

## CAIDA projects and funding

The measurements come from CAIDA's [MANIC](https://www.caida.org/projects/manic/) project
(Measurement and Analysis of Internet Congestion), which collects TSLP data from
[Archipelago (Ark)](https://www.caida.org/projects/ark/) vantage points.

Funding, as stated by each source:

- Jitterbug (PAM 2022): DARPA HR00112020014; NSF [OAC-1724853](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1724853) (PANDA) and [CNS-1925729](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1925729)
  (FANTAIL).
- Inferring Persistent Interdomain Congestion (SIGCOMM 2018): NSF [CNS-1413905](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1413905) and
  [CNS-1414177](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1414177) (Mapping Interconnection in the Internet).
- MANIC: DHS cooperative agreement FA8750-18-2-0049 and contract HHSP 233201600012C; NSF
  [CNS-1414177](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1414177), [CNS-1513283](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1513283), [CNS-1705024](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1705024) and [OAC-1724853](https://www.nsf.gov/awardsearch/showAward?AWD_ID=1724853).

## License

This dataset is available under the
[Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
If you use it, please cite both papers below.

## Citation

```bibtex
@inproceedings{carisimo2022jitterbug,
  title     = {Jitterbug: A New Framework for Jitter-Based Congestion Inference},
  author    = {Carisimo, Esteban and Mok, Ricky K. P. and Clark, David D. and Claffy, K. C.},
  booktitle = {Passive and Active Measurement (PAM 2022)},
  pages     = {155--179},
  year      = {2022},
  publisher = {Springer International Publishing},
  doi       = {10.1007/978-3-030-98785-5_7}
}

@inproceedings{dhamdhere2018inferring,
  title     = {Inferring Persistent Interdomain Congestion},
  author    = {Dhamdhere, Amogh and Clark, David D. and Gamero-Garrido, Alexander and Luckie, Matthew and Mok, Ricky K. P. and Akiwate, Gautam and Gogia, Kabir and Bajpai, Vaibhav and Snoeren, Alex C. and Claffy, K. C.},
  booktitle = {Proceedings of the 2018 Conference of the ACM Special Interest Group on Data Communication (SIGCOMM '18)},
  pages     = {1--15},
  year      = {2018},
  publisher = {ACM},
  doi       = {10.1145/3230543.3230549}
}
```
