# MORPH 生物过程外部参考验证

使用冻结 v70 的已存输入。脚本只读取原始表和稀疏计数，结果写入
`outputs/biological_reference_validation_20261121/`。Python 3.13，另需 curl 与 rg 在 PATH 可用。

```bash
python -m pip install -r validation/external_biology/requirements.txt
python validation/external_biology/run_all.py --repo-root . --check-only
python validation/external_biology/run_all.py --repo-root . --download-refs --primary-only
python validation/external_biology/run_all.py --repo-root . --download-refs --all --seed 20261121
```

`--check-only` 检查矩阵形状、ID、冻结根及队列，记录 URL 文件头请求。不给 GEO 五个 accession
的下载权限时，可以复用输出目录 `data/external_references/` 中已校验的文件。
重要脚本与真实处理语义见输出目录的 `07_REPRODUCIBILITY.md`。同名结果表会刷新。

- 两个 B-cell 参考在 GEO metadata 提取配对标签后分别评分。GSE194123 支持 Series TAR 或 9 个 GSM 官方文件。
- GSE110021 用提交者 voom 值。每 GSM 四个测序 lane 合成一个样本。
- GSE3893 需要每个平台的 Series Matrix 和同平台的 `GPL*.annot.gz`。若 GPL570 注释缺失，GPL96 可单独评价并标为部分结果。
- GSE176078 `state_auroc_by_programme.csv` **not generated**。GEO 下载未完整，且作者逐细胞注释与矩阵配对无法核验。五项全量入口会返回非零以显式标记该缺口。
- 空效应和未匹配 gene symbol 都不进入方向一致率分母。策略为去首尾空白、统一大写、同名取中位数；保留原始 GEO gene ID，请勿把未核实 alias 自动改名。
- `finalize.py` 汇总本次成功的结果、逐文件 hash、覆盖率及可用性记录。
