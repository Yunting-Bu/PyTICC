# 在 PyTICC 中自定义张量算符

从 `pyticc.tensor` 导入 `derive` 就能输入算符、核对推导、生成插件。插件向现有哈密顿量**加项**。如果原来的常数、实验能级或势能面已包含该贡献，先排除重复计入。

## 用生成的算符计算 OH 能级和 He–OH 散射

在装有当前 PyTICC 的环境中，从仓库根目录依次运行以下两条命令。

```bash
python example/custom_tensor/generate.py
python example/custom_tensor/python_run.py
```

1. [generate.py](../example/custom_tensor/generate.py) 定义两个算符并生成代码。`outputs/lambda_cd` 包含 OH 的 $p_D,q_D$ 离心畸变项，`outputs/relative_so` 包含 He–OH 的相对旋轨耦合。目录位于脚本旁。每组算符只需生成一次，导出不会覆盖已有目录。
2. [python_run.py](../example/custom_tensor/python_run.py) 用 `load_plugin` 绑定单体常数并将 `fs_terms=distortion` 传给 `prepare_diatom_monomer`。程序先输出修正后的 OH 能级，再用这个 OH 对象构造散射通道。第二个插件绑定 [model.py](../example/custom_tensor/model.py) 中的径向函数 `xi`，通过 `interaction_terms=spin_orbit` 进入 `build_ScattSystem`。

修改常数或径向函数后，直接重跑第二条命令即可。若偏好 TOML，生成代码后也可执行 `python example/custom_tensor/input_run.py`，同一组插件由 [input.toml](../example/custom_tensor/input.toml) 加载。示例使用简化的 OH 振动势和零背景相互作用势，让散射中的自定义旋轨项单独起作用。参数和网格仅供演示。

[derive.ipynb](../example/custom_tensor/derive.ipynb) 单独演示查询基组、查阅运算表、核对 $p_D$ 的张量写法和保存英文报告。

## 从算符到公式

```python
from pyticc.tensor import derive

derive()                                  # 按单体与双体查询基组
derive(basis="HundCaseA")                 # 查看量子数、适用条件、符号、张量秩和示例
derive(operators=True)                    # 查看运算语法和示例
derive(basis="HundCaseA", operators=True) # 只看此基组能用的运算

result = derive(
    basis="HundCaseA",
    operator="-p_D/2 * anti(N**2, hc(E(-2)*T(2,N,S)[+2]))",
)
result.show(steps=True)         # 写入英文推导文档，返回文件路径
print(result.parameters)        # {'p_D': 'constant'}
result.export("my_pd")          # 自动验证，只写入新目录
```

`result.show(steps=True)` 在当前工作目录生成英文 `derivation.md`，`result.validate()` 生成英文 `validation.md`。两个调用都返回绝对路径，不打印文档正文。可用 `result.show(steps=True, path="reports/p_D.md")` 和 `result.validate(path="reports/p_D_checks.md")` 指定文件名。内容一致时复用文件。默认文件名冲突时自动编号，显式指定的文件名冲突时会报错。只想生成插件时直接调用 `result.export("my_pd")` 即可，两个文档都在插件目录内。

这个例子取 $\Pi$ 态，采用 PyTICC 的 $P$ 项约定。写成

$$
A=E_{-2}[N\otimes S]^2_{+2},\qquad
P_0=-(A+A^\dagger),\qquad
H_{p_D}=\frac{p_D}{2}(N^2P_0+P_0N^2).
$$

$P_0$ 表示把内置常数 $P$ 设为 1、其余常数设为 0 的角矩阵。$[N\otimes S]^2_{+2}=N_{+1}S_{+1}$，$N=j-S$。在分子轴系，$j_{+1}$ 使 $\Omega$ 减 1，$S_{+1}$ 使 $\Sigma$ 加 1，$E_{-2}$ 使 $\Lambda$ 减 2。最终保留 $\Omega'=\Lambda'+\Sigma'$。先在有符号基上组装矩阵，再投影到宇称块。与文献或拟合程序交换参数时要核对符号和归一化。

`result.expr` 返回 SymPy 表达式。`Matrix` 表示保留态空间的矩阵，乘法隐含对中间态求和。`Reduced`、`Wigner6j`、`SumAllowedL`、`Project` 等保留约化矩阵元、重耦合、允许的轨道求和或网格投影。`result.show()` 在 Notebook 中排版显示该表达式，`result.markdown` 返回完整推导文本。报告的 $M_i$ 与生成函数中的 `mi` 一一对应。

## 如何选择基组

四种查询都使用 `derive`。Notebook 把查询结果排成英文表格，终端显示纯文本表格。查询不生成文件。`operator` 接收要推导的表达式，`operators=True` 用于查表，两者分开使用。

### 单体

根据要添加的哈密顿量项选择基组。例如，计算包含超精细结构时，分子转动常数修正仍用 `HundCaseA`，核自旋与电子自旋耦合用 `HundCaseA_HFS`。

| `basis` | `operator` 示例 | 作用位置 |
|---|---|---|
| `HundCaseA` | `B*N**2 - D*N**4 + H*N**6` 或 `gamma*dot(N,S)` | 分子精细结构，固定 $v,j,S,\lvert\Lambda\rvert$ 的有符号基 |
| `Atom_FS` | `A*dot(l,S)` | 固定 $l,S$ 的原子能级 |
| `Atom_HFS` | `a*dot(I1,j) + b*dot(I1,S)` | 原子超精细结构 |
| `HundCaseA_HFS` | `b_F*dot(I2,S) + c*dot(axis,Q1)` | 分子精细结构本征态与核自旋耦合的基组 |

### 无场双体

先按散射计算中两个单体的次序确定 X、Y。两边都未指定核自旋时用 `_FS`，一边或两边指定核自旋时用 `_HFS`。例如，原子有核自旋、分子只计精细结构时，选择 `AtomDiatom_HFS`，分子仍有 $f_Y=j_Y$。

| 体系 | X + Y | 精细结构 | 含核自旋 |
|---|---|---|---|
| 1+1 | 原子 + 原子 | `AtomAtom_FS` | `AtomAtom_HFS` |
| 1+2 | 原子 + 双原子分子 | `AtomDiatom_FS` | `AtomDiatom_HFS` |
| 2+1 | 双原子分子 + 原子 | `DiatomAtom_FS` | `DiatomAtom_HFS` |
| 2+2 | 双原子分子 + 双原子分子 | `DiatomDiatom_FS` | `DiatomDiatom_HFS` |

两体在固定总角动量 $J$ 和宇称 $P$ 的通道中计算，先把 $f_X,f_Y$ 耦合成 $F$，再把 $F,L$ 耦合成 $J$。两体标量积可收缩 X 和 Y 上的同秩张量，或者将相对轨道角动量 `L` 与任一侧的矢量收缩。`j_X` 不含核自旋，`f_X` 包含核自旋。`I1_X` 表示 X 的第一个核，`Q2_Y` 仅适用于有第二个核的分子 Y。核张量只能作用在已定义核自旋的一侧。

```python
derive("AtomAtom_FS", "a(R)*dot(S_X,S_Y)")
derive("AtomDiatom_HFS", "b(R)*dot(I1_X,S_Y)")
derive("DiatomAtom_FS", "xi(R)*dot(L,S_X)")
derive("DiatomDiatom_FS", "v(R)*dot(axis_X,axis_Y)")
derive("DiatomDiatom_HFS", "a(R)*dot(f_X,f_Y)")
```

2+1 顺序通过 Python 的 `interaction_terms` 加载。TOML 中混合体系使用 1+2 顺序，双体插件均配置在 `[[spin.interaction.plugins]]`。若通道使用全单体交换对称化，每个独立角矩阵必须保持交换对称性。需要把伙伴互换的两项写在同一系数下，例如 `xi(R)*(dot(L,S_X)+dot(L,S_Y))`。

## 算符查询表

| 写法 | 含义 | 示例 |
|---|---|---|
| `+`、`-`、`*`、`/`、`sqrt` | 线性组合、数值缩放和平方根 | `2*sqrt(6)/3*lambda_ss*T(2,S,S)[0]` |
| `V[q]`、`T(1,V)[q]` | 球分量 | `l[0]*S[0]` |
| `T(k,A,B)`、`couple(k,A,B)` | 耦合到秩 $k$，可用 `[q]` 选取 Hund case (a) 分量 | `T(2,N,S)[+2]` |
| `dot(A,B)` | 同秩标量积 | `dot(I1,S)` |
| `E(d)` | 有符号电子投影平移 $d$ | `E(-2)*T(2,N,S)[+2]` |
| `V**2`、`V**4` 等 | 单体精细结构中矢量平方的正整数幂 | `N**4` |
| `A @ B` | 保留空间内的矩阵乘积 | `N**2 @ N**2` |
| `anti(A,B)`、`comm(A,B)` | 反对易子、对易子 | `anti(N**2,dot(N,S))/2` |
| `dagger(A)`、`hc(A)` | 共轭转置、加上共轭转置 | `hc(E(-2)*T(2,N,S)[2])` |
| `a(R)`、`C(2,R)` | 径向系数、相对轴秩 2 张量 | `a(R)*dot(C(2,R),T(2,S_X,S_Y))` |
| `g(R,r,theta)` | 仅 `AtomDiatom_FS` 的局域网格系数 | `g(R,r,theta)*l_Y[0]*S_Y[0]` |

表中有些示例是构造完整算符的中间步骤。最终每个独立角矩阵都要满足实对称性。输入区分大小写，分子单体的总角动量用小写 `j`。

- `T(k,A,B)[q]` 是两个张量按 CG 系数耦合的球分量。`T` 可嵌套。`S[0]` 等价于 `T(1,S)[0]`。在单电子流形内只保留 `l[0]`。`E(d)` 将有符号的 $\Lambda$ 平移整数 $d$。
- `dot(A,B)` 是同秩张量的标量积。`dagger(A)` 取厄米共轭，`hc(A)` 给出 $A+A^\dagger$。`anti(A,B)` 和 `comm(A,B)` 给出 $AB+BA$ 和 $AB-BA$，都不含 $1/2$。
- `*` 表示系数乘法或按书写顺序组成的分量乘积，最右分量先作用。`@` 在两个算符之间插入当前块的投影。反对易子、对易子和矢量平方的高次幂使用块内矩阵乘法。截断基组时须确认所需中间态都在保留空间内。
- 超精细结构的 `I1,I2` 是核位点的秩 1 张量，`Q1,Q2` 是相应的秩 2 耦合张量，`axis` 是分子轴秩 2 张量。程序自动使用 `EigenBasis` 将有符号基上的约化元变换到精细结构本征态。自定义单体超精细项需要设置核自旋，当前不支持分子内部核交换筛选。
- 在 1+2 中，`l_X` 是原子电子轨道角动量，`S_Y` 是分子电子自旋。`xi(R)*dot(L,S_Y)` 和 `a(R)*dot(l_X,S_Y)` 需要各自的径向系数。也可用 `a(R)*dot(T(2,l_X,l_X),axis_Y)` 表示原子秩 2 张量与分子轴张量的标量积。电子自旋偶极相互作用可写为 `-sqrt(6)*d(R)*dot(C(2,R),T(2,S_X,S_Y))`。所有角动量以 $\hbar$ 为单位。
- 每项至多一个待绑定的能量参数。纯数字按绑定的单位处理。可以用 `operator={"rot": "B*N**2", "so": "A*l[0]*S[0]"}` 给多项命名。输入按受限数学语法解析，支持实数、有理数及 `sqrt`。仅已实现约化元和投影规则的组合可用，输出的每个独立角矩阵必须实对称。

## 生成并加载插件

也可以把定义写进 `pd.toml`，用 `python -m pyticc derive pd.toml -o my_pd` 导出。安装当前项目后也可用 `pyticc derive`。

```toml
basis = "HundCaseA"

[operators]
distortion = "-p_D/2 * anti(N**2, hc(E(-2)*T(2,N,S)[+2]))"
```

每个插件目录包含 `definition.toml` 原始输入、`derivation.md` 解析推导、`kernel.py` 数值代码、`plugin.toml` 接口信息和 `validation.md` 验证记录。生成代码调用 PyTICC 数值例程。`prepare(context)` 准备角矩阵，`evaluate(prepared, parameters, ...)` 返回 Hartree，维度为 `[bra, ket]` 或 `[R, bra, ket]`。`export` 默认复用相同角核，`backend="auto"` 在独立调用时根据 `device` 选择 NumPy 或 JAX。散射传播沿用计算输入中的设备设置。

在已有的散射输入中添加

```toml
[[spin.diatom.plugins]]
path = "my_pd"
[spin.diatom.plugins.parameters]
unit = "kHz"
p_D = 10.0
```

原子项使用 `[[spin.atom.plugins]]`。各路径相对于**计算输入文件**。把 `enabled = false` 写在对应的插件表内可停用该项。分子常数随振动态变化时，用插件表内的 `parameters_csv = "coeffs.csv"` 替换整个 `parameters` 表，列名为 `v`、所有参数名和 `unit`，每个保留的 $v$ 一行。

```csv
v,p_D,unit
0,10.0,kHz
1,12.0,kHz
```

两体插件由 `derive("AtomDiatom_FS", "xi(R)*dot(L,S_Y)").export("relative_so")` 生成。把 [model.py](../example/custom_tensor/model.py) 放在输入文件旁，添加

```toml
[[spin.interaction.plugins]]
path = "relative_so"
[spin.interaction.plugins.parameters]
unit = "cm-1"
xi = "model.py:xi"
```

`xi(R)` 接收一个以 bohr 为单位的正实数，返回标量。局域网格函数目前仅在 `AtomDiatom_FS` 支持 `g(R,r,theta)` 和 `g(R,r,theta)*l_Y[0]*S_Y[0]`，后者在投影前乘 $\Lambda\Sigma$。函数接收标量 `R` 与展平的等长数组 `r` 和 `theta`，长度用 bohr，角度用弧度，返回实标量或同形实数组。能量单位可用 `au`、`cm-1`、`eV`、`Hz`、`kHz`、`MHz`、`GHz`，默认 `au`。

**只加载可信的插件和回调。** 加载插件及 `文件.py:函数` 会执行指定的 Python 文件。直接使用 Python 时也可用 `result.bind({"p_D": 10}, unit="kHz")` 或 `pyticc.plugins.load_plugin("my_pd", {"p_D": 10}, unit="kHz")` 得到可传给 `fs_terms` 的项。超精细结构和两体相互作用分别传给 `hfs_terms`、`interaction_terms`。

## 核对结果

`result.validate()` 可单独运行小规模检查，保存英文验证报告并返回文件路径。导出时会比较生成代码和解释执行的矩阵，检查有限值、实对称性和通道子块。有符号基还检查反演宇称，涉及标量重耦合的基组用显式 CG 求和抽查 6j 规则。若测试块上某项全为零，报告会提示。应在目标量子数上核对非零元、相位、参数单位与基组收敛。测试使用合成数据，不提供从头算势能面或拟合常数。
