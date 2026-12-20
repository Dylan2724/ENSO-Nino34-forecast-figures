# Seasonal forecast skill of three Niño3.4 indices

Reproduce Figures 1–17 of the JGR Atmospheres manuscript (revision 27) from the supplied plotting data. The scripts render 600 dpi PNGs with the noninteractive Matplotlib backend. They need neither Microsoft Word nor access to the original project directory.

本目录提供修 27 正文图 1–17 的绘图脚本和制图所需数据。安装依赖后可离线重绘。模型训练、原始海温档案和自助抽样计算不在本目录中。图 2、9、10 可单独成组绘制。

## Quick start / 运行方法

Use Python 3.12 in an isolated environment. The reference run used Python 3.12.7 on Windows with DejaVu Sans supplied by Matplotlib.

```sh
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux. From this directory, run

```sh
python -m pip install -r requirements.txt
python verify.py --inputs-only
python plot_all.py
python verify.py
```

The output files are `figures/f1.png` through `figures/f17.png`. A rerun replaces the requested PNGs. To draw Figures 2, 9 and 10 only, use

```sh
python plot_all.py --group 02_09_10 --output figures
```

## Figure index / 图号索引

The group key is the part between `fig` and `.py` in the script name. Each script in `scripts/` also runs on its own. Input paths below are relative to `data/`. Some original filenames retain earlier figure numbers. Use this table for the current numbering.

| Figure | Script | Inputs | Content |
|---|---|---|---|
| 1 | fig01.py | pacific_1997.npz, indices.csv, ne_110m_land.geojson | Lead-specific MLP and joint GRU. The illustration uses 1997 Pacific grids and index histories from 1993–1997. |
| 2 | fig02_09_10.py | Fig2_three_models_ACC_RMSE.csv | ACC and RMSE by lead for three models, three indices and two hindcasts. |
| 3–5 | fig03_05.py | monthly_skill.csv | ACC by initialization month and lead. The third row subtracts the first period from the second. |
| 6–8 | fig06_08.py | monthly_skill.csv, Fig3_within_model_index_differences.csv, Fig4_paired_tests.csv | Pairwise ACC contrasts. Diamonds mark the largest absolute grid differences. Dots show unadjusted paired tests with p < 0.05. |
| 9 | fig02_09_10.py | input_contrasts.csv | Six input configurations with paired 95% intervals for mean ACC differences. |
| 10 | fig02_09_10.py | fixed1980_nonoverlap_contrasts.csv | Mean paired contrasts under fixed training, with unadjusted between-period p values. |
| 11–13 | fig11_14.py | fixed1980_lead_contrasts.csv | Lead-specific paired contrasts. The Holm family contains 108 tests. |
| 14 | fig11_14.py | Fig7D_fixed1980_three_models12.csv | Absolute ACC at lead 12 and changes between periods. Nine tests enter the Holm correction. |
| 15 | fig15_17.py | saliency.csv, pacific_cells.csv, shapefiles/ | R minus N sensitivity at leads 3, 6 and 12. The native grid joins to the 478 input cells by bin_code. |
| 16 | fig15_17.py | three_target_windows/window_lead_scores.csv | Test ACC for 12 windows and 24 leads. Diamonds identify retrospective maxima. |
| 17 | fig15_17.py | validation_windows/test_leads_Holm24.csv | Validation-selected minus fixed 12-month ACC. Holm correction is applied to 24 leads separately for each index and period. |

## Interpretation / 数据说明

- N, R and RR denote Niño3.4, rNiño3.4 and rrNiño3.4. For a contrast A−B, a positive ΔACC favors A. ACC is dimensionless. RMSE is reported in °C.
- Lead and history length are in months. Initial month 1 is January. The main verification periods are 1981–2025 and 2011–2025. Figures 10–14 use disjoint 1981–2010 and 2011–2025 samples with training fixed at 1850–1980. Figures 16–17 also show 2021–2025.
- Interpolation in Figures 3–8 is for display. Peaks and pointwise significance use the original monthly grid. In the persistence RR−R panels all cells tie to numerical precision.
- The plotted statistics, paired intervals and p values are archived inputs. Several scripts check the sample sizes, dimensions and statistics specific to this manuscript. Update these checks when adapting the code to other experiments.
- The map layers in `ne_110m_land.geojson` and `shapefiles/natural_earth/physical/` are from Natural Earth at 1:110 million scale. The plotting code uses local copies for offline rendering.

## Verification / 复现核验

`data.sha256` records the 25 input checksums. `reference.json` contains the dimensions and RGB pixel hashes of the 17 figures embedded in the manuscript. Run `python verify.py --exact` after a full render to require exact RGB equality. Use `--output PATH` with both commands for a custom directory. Font rendering and native library versions can affect raster output across platforms. The default check reports such pixel differences and still requires matching input checksums, dimensions and 600 dpi.

校验脚本逐项检查输入文件、图像尺寸和分辨率。加上 `--exact` 后，任何 RGB 像素差异都会使校验失败。图 16 的菱形表示测试期内回顾性最优窗口，图 17 的窗口由训练末段验证集选定。

