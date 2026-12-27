# 数据来源和公开基准参考

本项目主实验使用用户提供的 Polish 2383-bus 静态网络和 365 天仿真曲线。公开数据只用于来源说明、外部复现或跨网络泛化，不把不同网络的 PTDF、母线编号或机组参数直接混用。

## 主网络

- **MATPOWER / Polish 2383-bus family**：MATPOWER 官方案例库中的大规模 Polish 系统案例（常见名称包括 `case2383wp`）。静态网络文件应以实际下载的 case 文件和许可证为准；本项目的 `bus.csv`、`branch.csv`、`gen.csv`、`ptdf.csv` 是用户提供的具体版本，不能仅凭案例名称推断所有参数。
- Zimmerman, Murillo-Sánchez, Thomas, “MATPOWER: Steady-State Operations, Planning, and Analysis Tools for Power Systems Research and Education,” *IEEE Transactions on Power Systems*, 2011. DOI: 10.1109/TPWRS.2011.2181411.

## 可用于补充或泛化的公开数据

- **IEEE 118-bus / IEEE 300-bus**：MATPOWER/PGLib-OPF 中的标准网络。适合做小规模可重复基线，但需要自行配置 365 天负荷、风光可用功率和 UC 参数。
- **PEGASE 2869-bus**：Josz et al., “AC Power Flow Data in MATPOWER and PEGASE Format,” *IEEE Transactions on Smart Grid*, 2016. DOI: 10.1109/TSG.2015.2422135. 适合验证大规模静态图编码和 PTDF 潮流计算。
- **RTS-GMLC**：Barrows et al., “The IEEE Reliability Test System—Grid Modernization Lab Consortium Version,” *IEEE Transactions on Power Systems*, 2020. DOI: 10.1109/TPWRS.2019.2928053. 提供时序负荷、可再生资源和运行场景，更适合检验 UC/ED 的时间变化，但网络规模与 2383 节点不同。
- **ACTIVSg2000 / ACTIVSg10k**：由 Texas A&M ACTIVSg 系列提供的大规模合成网络。适合测试大图可扩展性；必须重新生成本网络的 PTDF，并补齐 UC、成本、排放和风光接入映射。
- **PGLib-UC**：适合获得 UC 参数、成本和约束形式的公开算例参考。若用于论文，需记录版本、许可证和具体算例名称。

## 组合公开数据时的规则

1. 每个网络单独保存 `bus/branch/gen/PTDF`，不能跨网络拼接矩阵。
2. PTDF 的行、列顺序必须与该网络的 branch、bus 映射一致。
3. 公开网络通常不同时提供 365 天逐时风光可用功率、碳排放因子和真实 UC 初始状态，这些必须来自公开时序数据或明确的情景假设。
4. 论文中区分：用户 2383-bus 确定性仿真主数据、公开网络外部泛化数据、以及自行构造的碳价/排放情景。

## 碳排放基准参数

- 排放因子换算依据：IPCC, *2006 IPCC Guidelines for National Greenhouse Gas Inventories*, Volume 2: Energy, Chapter 2, Table 2.2（煤种默认燃烧排放因子，单位 kg CO2/GJ）。本项目采用约 94.6 kg CO2/GJ 的煤炭参考因子，并假设发电效率 38%，得到 `94.6 x 3.6 / 1000 / 0.38 ~= 0.896 tCO2/MWh_e`，取 0.90 作为燃煤等效基准。这是情景基准，并非逐机组测量值。
- 阶梯碳价 30/60/120 CNY/tCO2、免费配额 0.60 tCO2/MWh_load 和分段宽度均为固定研究基准设定，不是市场现价或外部数据集字段。正式实证若要声称市场情景，应另行记录所用市场、日期、价格序列、汇率/单位换算和来源。
- 温室气体口径为机组运行阶段直接 CO2；不含上游燃料、建设、甲烷等生命周期排放。所有机组统一燃煤等效因子是由于源 `gen.csv` 不含燃料类型，仅用于当前可运行基线。应将此限制作为数据局限，并在取得机组燃料或热耗率后替换。
