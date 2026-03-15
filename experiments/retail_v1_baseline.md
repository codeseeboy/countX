# Experiment: Retail V1 Baseline

## Configuration

| Parameter    | Value         |
|-------------|---------------|
| Dataset     | retail_v1     |
| Model       | YOLOv8n       |
| Epochs      | 60            |
| Image Size  | 640           |
| Batch Size  | 8             |
| Workers     | 2             |
| Seed        | 42            |
| GPU         | RTX 3050      |

## Dataset Stats

| Metric         | Value |
|---------------|-------|
| Train images  | 145   |
| Val images    | 33    |
| Total boxes   | 714   |
| Classes       | 12    |

### Class Distribution (Full Dataset)

| Class                           | Boxes | % of total |
|--------------------------------|-------|------------|
| pepsi_20oz                     | 168   | 23.5%      |
| redbull_iced_vanilla_berry_12oz | 86   | 12.0%      |
| redbull_white_peach_12oz       | 78    | 10.9%      |
| pepsi_diet_20oz                | 44    | 6.2%       |
| pepsi_wild_cherry_20oz         | 42    | 5.9%       |
| pepsi_zero_sugar_20oz          | 42    | 5.9%       |
| redbull_coconut_berry_12oz     | 42    | 5.9%       |
| redbull_juneberry_12oz         | 40    | 5.6%       |
| redbull_pink_wildberry         | 42    | 5.9%       |
| redbull_strawberry_apricot_12oz | 44   | 6.2%       |
| redbull_tropical_12oz          | 44    | 6.2%       |
| redbull_watermelon_12oz        | 42    | 5.9%       |

> ⚠ pepsi_20oz is overrepresented (~4× average). Note for future data collection.

## Results

> Training completed.

| Metric      | Value   |
|------------|---------|
| mAP50      | 0.995   |
| mAP50-95   | 0.819   |
| Precision  | 0.984   |
| Recall     | 0.967   |

### Per-Class Recall

| Class | AP50 | Recall |
|-------|------|--------|
| pepsi_20oz | 0.995 | 1.000 |
| pepsi_diet_20oz | 0.995 | 1.000 |
| pepsi_wild_cherry_20oz | 0.995 | 1.000 |
| pepsi_zero_sugar_20oz | 0.995 | 0.798 |
| redbull_coconut_berry_12oz | 0.995 | 1.000 |
| redbull_iced_vanilla_berry_12oz | 0.991 | 0.933 |
| redbull_juneberry_12oz | 0.995 | 0.872 |
| redbull_pink_wildberry | 0.995 | 1.000 |
| redbull_strawberry_apricot_12oz | 0.995 | 1.000 |
| redbull_tropical_12oz | 0.995 | 1.000 |
| redbull_watermelon_12oz | 0.995 | 1.000 |
| redbull_white_peach_12oz | 0.995 | 1.000 |

## Observations

- The YOLOv8n model converged very quickly, achieving exceptional mAP50 (0.995) despite the small dataset.
- The high performance is likely because the current dataset (`Dataset/train/`) has very clean, consistent imagery. We will need to test on real-world raw shelf images to see if the model generalizes.
- Lower recall observed for `pepsi_zero_sugar_20oz` (0.798) and `redbull_juneberry_12oz` (0.872), which might be due to dataset size or specific visual occlusions.
