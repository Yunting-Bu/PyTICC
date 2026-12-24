# PyTICC 终端界面

在仓库根目录启动。安装时需启用 `ui` 依赖。

```bash
pyticc ui
pyticc ui example/CaHe_3P
pyticc ui example/ArHF_electric/parameter/input.toml
pyticc ui example/MgNH_magnet
pyticc ui /path/to/smatrix.ptsm
```

## 从示例开始

1. 按 **Enter** 打开 Ar+HF，或在 **Browse examples** 中直接选择其他算例。也可以用 **Ctrl+O** 打开已有计算输入、UI 项目或 S 矩阵归档。只有运行时才加载势能面和插件，请只运行可信输入。
2. 用 **Alt+1** 至 **Alt+5** 查看项目和 PES、单体、通道和外场、网格、传播参数。在 **Project / PES → More settings** 中修改路径和势能面文件。表单按原输入中的表分组，数组使用 TOML 语法。用 **TOML…** 增删参数或插件表。**Python…** 可用 NumPy 预览和生成能量数组，单位跟随原能量字段。
3. 按 **F5** 运行完整输入，**F6** 停止。每个任务有独立目录。示例默认写入该示例的 `results/pyticc-ui/`，模型、常数表和插件的相对路径仍从 `parameter/` 解析。
4. 用 **Alt+6** 打开 **Results**。选择能级、通道、场扫描或 S 矩阵报告。**Export…** 导出当前报告，**S ↓** 导出可由 `pyticc.postprocess.load_smatrix` 读取的 `.ptsm`。**Tasks…** 按项目、计算步骤、状态和本地启动时间列出任务。选中一行查看计算参数及完整目录，按 **Enter** 打开报告。

**Ctrl+S** 保存可再次编辑的 UI 项目，包括路径、计算参数、能量生成代码和后处理设置。**More settings → Input ↓** 单独导出可供 `pyticc run` 使用的计算输入。导出保留参数值，会重新排版并去掉注释。相对路径保持原样，建议把导出的输入放在原输入目录。每次运行的 `project.toml` 也保存了路径基准，可在 UI 中重新打开。

## 从零新建

按 **Ctrl+N**，在 **Start from scratch** 选择碰撞体系，再到 **Project / PES → Model** 选择计算模型。工作目录默认为当前目录，结果写入其下的 `results/`。选定 PES loader 后显示对应的文件或 Python 接口。**More settings** 中可修改项目名、运行目录及其他选项。

在 **Channels** 构造通道后，到 **Propagation** 选择 `collision`，点 **Entrance…**。按量子数及阈值（cm⁻¹）选中入射通道，按 **Enter** 确认。编号 n 与通道报告一致。程序将阈值加到输入的碰撞能上，得到总能量。

**Hyperfine** 适用于 A+B、A+BC 和 AB+CD。在 **Monomers** 分别填写原子核自旋 I 或双原子分子两核的自旋。原子超精细常数用字典输入，默认单位 MHz，分子常数用 CSV。无内部结构的原子选 **Structureless atom**。A+B 使用返回 SpinResolvedPES 的 Python 工厂函数。

## 自定义算符

在 **Monomers → Operator…** 选择单体和算符类型，或在 **Channels → Operator…** 添加双体相互作用。点击符号面板中的按钮，在光标处插入单个符号或替换选区。点击 **Coefficients** 或 **Radial** 行末的 **＋**，输入名称后确认，再点新按钮插入。径向函数会自动补上 `(R)`。按钮在本次编辑期间按基组保留，也可直接键入公式。点击 **Derive** 后，按名称填写系数。径向函数填入文件和函数名，例如 `coeff.py:d`。

**Export + use** 会在新目录中生成插件、推导和验证报告，并把插件加入当前输入。按 **Ctrl+S** 保存项目。已有物理项会保留，请避免重复计入。用 **More settings** 查看分步项目的插件配置，已有计算输入可用 **TOML…** 修改。仅运行可信插件和回调。

## 外场和插件

新建项目时，`A+BC` 和 `AB+CD` 都可选择 `Electric field` 或 `Magnetic field`。先在 **Channels** 填写两个单体共用的场强、单位、M 和 lmax。磁场选择总宇称，电场在 M = 0 时可以选择反射对称性。再到 **Monomers** 分别设置 X 和 Y 的响应表或 Zeeman 常数。

- **Field plugins** 加载单体外场插件，例如 `[{path="stark", parameters={mu=0.5}}]`。只用插件时留空响应表或 Zeeman 常数。磁场中同时使用默认 Zeeman 项时填 `{}`。
- **Channels → Interaction plugins** 加载双体插件，例如 `[{path="pair", parameters={d="coeff.py:d"}}]`。插件目录和系数文件相对于 Workspace。仅运行可信代码。
- 新建项目使用单一场强。扫描时打开计算 TOML，例如 `MgNH_magnet`，在 **Channels** 选择单位 G，填写 `strength = [5.0, 10.0]`。运行后在 **Results → Field scan** 查看结果。

例如，打开 `ArHF_electric`，在 **Channels** 将 `strength` 改为 `[0.0, 25.0, 50.0]`，即可按场强扫描。程序会切换到 `strengths`。使用显式偶极矩阵的模型只支持单场强。自定义张量示例需先按 [示例说明](../example/custom_tensor/README.md) 生成插件。

## 离线后处理

按 **Alt+7** 打开 **Post-process**。已完成的散射任务会自动填入归档路径，也可直接选取已有文件。用 `runs/*/smatrix.ptsm` 这样的通配符组合相容的分波。单个分波的截面和速率只包含该分波的贡献，需自行检查分波和能量收敛性。

- **States…** 从归档中读取初态和末态，也可以输入 `v=0, j=0` 这样的量子数。末态留空会保留所有可用末态。
- 可计算跃迁、T 矩阵或捕获概率，积分截面、微分截面、碰撞速率和热速率。能量范围用 cm⁻¹，场强范围和 CSV 导出共用 **Field unit**，默认电场用 kV/cm、磁场用 G，温度用 K。微分截面要求精确 CC，极角网格覆盖 0 到 π，方位角和入射方向沿用核心默认值。
- 点 **Analyze** 或按 **F5**，完成后在 **Results** 查看和导出 `observable.csv`。核心发出的警告保留在日志和 **Warnings** 报告中。

## 分步项目与旧任务

**New** 打开分步表单，可单独准备单体、构建通道、生成网格或运行传播。原生 TOML 项目由 `pyticc.run` 完整执行，适用于三原子能级、三原子与双原子碰撞、外场、自旋、Delves 和插件等输入。分步表单里的体系列表只对应分步工作流。

新任务使用 TOML 配置和状态、纯文本日志、CSV 数据表、`.ptg` 势能网格和 `.ptsm` 散射归档。旧任务目录下的文本报告仍可只读查看。旧网格需要重新生成，旧项目中手动选定的入射通道需要重新选择。旧版矩阵文件不能直接用于新后处理。
