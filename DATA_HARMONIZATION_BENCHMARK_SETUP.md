# Data Harmonization Benchmark 接入说明

本项目将 `Data Harmonization Benchmark` 视为 **大量实例数据** 场景。

## 1. 推荐目录结构

将基准数据放入：

```text
datasets/
  LargeInstance/
    DataHarmonizationBenchmark/
      datasets/
        datasets/
          GDC/
          OpenData/
          TPC-DI/
```

系统会自动把这些子目录识别为：

- `DataHarmonizationBenchmark:GDC`
- `DataHarmonizationBenchmark:OpenData`
- `DataHarmonizationBenchmark:TPC-DI`

## 2. 当前实现方式

当前代码已经完成以下支持：

- `dataset_loader.py` 可识别 `LargeInstance` 类别
- 可自动枚举 `DataHarmonizationBenchmark:<subset>` 形式的数据集名称
- 会将该类数据集标记为 **大量实例数据**
- 智能体会优先选择 `sld_large_distribution` 工具链
- 实例级别匹配已加入字段分布特征：
  - 缺失率相似度
  - 唯一值比例相似度
  - 高频值集合重叠
  - 平均文本长度相似度
  - 数值分布相似度

## 3. 与现有实例数据集的关系

- `Structured / Textual / Dirty`：统一视为 **少量实例数据**
- `LargeInstance / DataHarmonizationBenchmark:*`：统一视为 **大量实例数据**

## 4. 后续建议

如果后续获取到 `Data Harmonization Benchmark` 的真实表对、字段对齐真值或标准训练/测试拆分，建议进一步补充：

- 专用的训练/验证/测试适配脚本
- 更细粒度的字段分布统计特征
- 针对大量实例数据的候选采样与分批匹配逻辑
