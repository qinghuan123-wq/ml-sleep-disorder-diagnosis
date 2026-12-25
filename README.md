# ml-sleep-disorder-diagnosis
# 项目名称：基于机器学习的医疗睡眠障碍分类项目

## 简介

使用  **Sleep Health and Lifestyle Dataset**（374 条样本、13 个原始字段），构建三分类模型预测个体是否存在 **无睡眠障碍 / 失眠 / 睡眠呼吸暂停**。当前版本已完成数据检查、统计描述与 `scikit-learn` 预处理 Pipeline 设计；模型训练与评估。

## 项目背景与目标

睡眠障碍与作息、压力、体力活动、心率等生活方式因素密切相关。本项目基于可解释的生活方式与生理特征，建立可复现的睡眠障碍分类流程。

- **输入**：性别、年龄、职业、睡眠时长、睡眠质量、体力活动水平、压力水平、BMI 类别、血压、心率、每日步数等特征。
- **输出**：睡眠障碍三分类结果：`None`（无睡眠障碍）、`Insomnia`（失眠）、`Sleep Apnea`（睡眠呼吸暂停）。
- **目标**：完成数据清洗与预处理，使用交叉验证和超参数搜索获得稳健分类模型，并用 Accuracy、Macro-F1、AUC 评估。

## 数据

- **来源**：Sleep Health and Lifestyle Dataset
- **样本量**：374 条；原始 13 列；剔除 `Person ID` 与目标变量后，建模特征 11 个
- **目标变量**：没有睡眠障碍、失眠、睡眠呼吸暂停（三分类）
- **缺失情况**：`Sleep Disorder` 有 219 条缺失，建模前显式映射为 `None` 类别
- **主要字段**：Gender、Age、Occupation、Sleep Duration、Quality of Sleep、Physical Activity Level、Stress Level、BMI Category、Blood Pressure、Heart Rate、Daily Steps

## 方法

- **预处理**：数值特征中位数填充 + `StandardScaler` 标准化；类别特征众数填充 + `OneHotEncoder` 编码；使用 `ColumnTransformer` + `Pipeline` 封装，避免数据泄漏。
- **目标处理**：将 `Sleep Disorder` 缺失值映射为 `None`，使用 `LabelEncoder` 编码三分类标签。
- **模型**：逻辑回归（基线）、随机森林、XGBoost（待训练/评估）。
- **验证与调参**：`train_test_split` 分层划分，`StratifiedKFold` 交叉验证，`GridSearchCV` / `RandomizedSearchCV` 超参数搜索。
- **评估指标**：Accuracy、Macro-F1、AUC（多分类 OvR）。

## 项目完整流程概述

1. 读取 CSV，检查数据形状、字段类型与缺失情况。
2. 使用 `info()` 与 `describe()` 完成数据质量检查与统计描述。
3. 将 `Sleep Disorder` 缺失值映射为 `None`，并编码三分类标签。
4. 划分数值特征与类别特征。
5. 构建 `ColumnTransformer` 预处理流水线。
6. 使用 `Pipeline` 封装预处理与模型。
7. 分层划分训练集与测试集。
8. 使用 `StratifiedKFold` 进行交叉验证。
9. 训练基线模型并对比逻辑回归、随机森林、XGBoost。
10. 使用 `GridSearchCV` / `RandomizedSearchCV` 调参。
11. 使用 Accuracy、Macro-F1、AUC 评估并生成混淆矩阵。
12. 将 Notebook 导出为 HTML 放入 `notebooks/`，关键图表放入 `results/`。

## 结果

当前可见 Notebook 输出覆盖数据加载、`info()` / `describe()` 与预处理 Pipeline 设计，**尚未包含模型训练与评估输出**。提交前请用 `notebooks/sleep.html` 中的真实结果替换“待补充”。

### 已完成的数据探索关键统计

| 指标             | 均值    | 范围       |
| :--------------- | :------ | :--------- |
| Sleep Duration   | 7.13    | 5.8–8.5    |
| Quality of Sleep | 7.31    | 4–9        |
| Stress Level     | 5.39    | 3–8        |
| Heart Rate       | 70.17   | 65–86      |
| Daily Steps      | 6816.84 | 3000–10000 |

### 模型评估结果（待补充）

| 模型                     | Accuracy | Macro-F1 | AUC (OvR) | 状态         |
| :----------------------- | :------- | :------- | :-------- | :----------- |
| 逻辑回归（基线）         | 待补充   | 待补充   | 待补充    | 待训练/评估  |
| 随机森林                 | 待补充   | 待补充   | 待补充    | 待训练/评估  |
| XGBoost                  | 待补充   | 待补充   | 待补充    | 待训练/评估  |
| 网格搜索调参后的随机森林 | 待补充   | 待补充   | 待补充    | 计划最终模型 |

## 未来可改进的方向

- 数据量较小（374 条），模型泛化能力有限，需依赖交叉验证评估稳定性。
- `Sleep Disorder` 缺失值映射为 `None` 是基于数据背景的假设，需在报告中说明。
- 类别分布可能不平衡，应重点关注 Macro-F1 与各类别召回率，而非仅看 Accuracy。
- 将 `Blood Pressure` 解析为收缩压与舒张压两个数值特征。
- 对 `Occupation` 做频次编码或分组，降低高基数类别影响。
- 增加模型对比与调参：逻辑回归、随机森林、XGBoost、LightGBM；使用 `GridSearchCV` / `RandomizedSearchCV` 继续调参。
- 增加 SHAP / permutation importance 可解释性分析，并保存最优 Pipeline。
具体代码链接：https://qinghuan123-wq.github.io/ml-sleep-disorder-diagnosis/sleep.html
