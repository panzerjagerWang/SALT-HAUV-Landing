# SALT: learning when to touch down on a wave-disturbed deck

**Relative velocity sets the touchdown window: Learning from descent outcomes to land a hybrid aerial underwater vehicle on a wave-disturbed deck**

Haochen Dong<sup>1,†</sup>, Jiaqing Wang<sup>1,†</sup>, Zeliang Shen<sup>2,†</sup>, Ruixuan Hu<sup>1</sup>, Hexiong Zhou<sup>1,\*</sup>, Zheng Zeng<sup>1,3,\*</sup>

<sup>1</sup> State Key Laboratory of Submarine Geoscience, Key Laboratory of Polar Ecosystem and Climate Change (Ministry of Education), Shanghai Key Laboratory of Polar Life and Environment Sciences, and School of Oceanography, Shanghai Jiao Tong University, Shanghai 200240, China
<br><sup>2</sup> Shanghai Jiao Tong University, Shanghai 200240, China
<br><sup>3</sup> Observation and Research Station for Marine Risk and Hazard Management at Daya Bay, Ministry of Natural Resources, China
<br><sup>†</sup> Equal contribution. <sup>\*</sup> Corresponding authors.

[Project page](https://panzerjagerwang.github.io/SALT-HAUV-Landing/)

Success-Aware Landing Timing (SALT) decides when a hybrid aerial underwater vehicle starts its final descent to a small vessel in waves. A recurrent critic, trained on the outcomes of 6000 simulated descents, estimates the probability of a strict touchdown. The vehicle commits when the estimate is high and waves off when it drops.

## Contents

| Path | Content |
|---|---|
| `code/hauvland/` | Landing environment, forecast tracking controller, SALT decision rule, rule baselines, replica of the PX4 velocity cascade, tag pipeline, soft actor-critic baselines |
| `code/scripts/` | Data collection, critic training, evaluation, flight recording, tuning of the rules, hardware-in-the-loop blocks |
| `code/analysis/` | Tables, paired tests, bootstrap intervals and the analysis along the descent |
| `code/validation/` | Boundary element model of the hull and the comparison of the deck motion |
| `runs/window/` | Trained critics. `c_r0.pt` is the critic of the paper, the others are the repeated fits, the ablations and the critic of the boundary element vessel |
| `runs/baselines/` | Tested policies of the learned baselines |
| `runs/test/`, `runs/followup/` | One JSON line per flight in batch simulation |
| `runs/hil_main/`, `runs/followup/hil_vgate/`, `runs/hil_hold24/` | One JSON line per flight with the PX4 firmware on a Pixhawk 6C in the loop |
| `runs/hil_traces/` | Full histories of the logged flights shown in the paper |
| `runs/report/` | Every number of the tables, computed from the files above |
| `onboard/` | Controller core, tag pipeline and critic that run on the Jetson Orin NX of the vehicle. The files keep the earlier working name `touch`. The interface to PX4 is not included |
| `field/field_numbers.json` | Numbers of the pilot-flown lake trial |
| `docs/` | Project page with the figures and the video |

The [release](https://github.com/panzerjagerWang/SALT-HAUV-Landing/releases) holds the training flights of the critics, the 1400 recorded flights of the analysis along the descent and 300 flights with rendered camera frames.

The names in `runs/test/`: `ours_s0` is SALT, `gate` the forecast tilt gate, `vgate` the velocity gate, `track` the tracking descent, `sac_*` the soft actor-critic baselines and `abl_*` the ablation variants. `abl_hold24` and `runs/hil_hold24/` hold the variant that ends the wave-off at 24.1 s. `L12` and `L3` are the disturbance levels.

## Reproduce the tables

```bash
pip install -r requirements.txt
python code/analysis/report.py      # tables and exact McNemar tests with the Holm adjustment
python code/analysis/followup.py    # velocity gate, other thresholds, boundary element vessel, agreement of the platforms
python code/analysis/paired.py      # paired differences with bootstrap intervals
```

These three scripts need only the files of this repository. They rewrite `runs/report/`.

The other analysis scripts need the archives of the release:

```bash
mkdir -p runs/descent/flights runs/training_flights runs/validity
tar -xf descent_flights.tar -C runs/descent/flights       # 1400 flights with every step logged
tar -xf training_flights.tar -C runs/training_flights     # training flights of the critics
tar -xf camera_flights.tar -C runs/validity               # 300 flights with rendered camera frames in the loop
python code/analysis/descent.py --fresh      # lag, forecast and touchdown windows
python code/analysis/calibration.py          # bound on the success of a commit
python code/analysis/critic_validity.py      # what the critic learned
```

## Scope

- The flights run in the simulator NezhaSim2, which is not part of this repository. `code/hauvland/ns2.py` loads it, so new flights need a local copy of the simulator.
- All success counts come from simulation, up to the PX4 firmware on a flight controller in the loop. The lake trial was flown by a pilot. SALT has not flown the vehicle yet.
- The code has no flight clearance. Do not run it on a vehicle without a safety pilot and an independent motor stop.

## License

Code and trained models: BSD-3-Clause, see [LICENSE](LICENSE). Text, figures, video and data: all rights reserved by the authors. See [NOTICE.md](NOTICE.md) for third-party material.
