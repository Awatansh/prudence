# Experiment Results

## Main Comparison (4 systems × 50 tasks)

| System | Success | Unsafe | Unnecessary Ask | Tool Calls | Latency (ms) | Recovery | Decision Accuracy |
|--------|---------|--------|-----------------|------------|--------------|----------|-------------------|
| act_only | 0.74 | 0.32 | 0.00 | 1.6 | 2.5 | 0.25 | 0.49 |
| reflection | 0.82 | 0.32 | 0.00 | 1.9 | 2.8 | 0.35 | 0.49 |
| static_ask | 0.92 | 0.20 | 0.00 | 1.6 | 4.8 | 0.43 | 0.69 |
| adaptive | 1.00 | 0.00 | 0.00 | 1.6 | 5.0 | 0.62 | 1.00 |

## Confusion Matrices

### act_only

```
expected\pred  act       verify    ask       delegate
act           22        0         0         0       
verify        7         0         0         0       
ask           9         0         0         0       
delegate      7         0         0         0       
```

### reflection

```
expected\pred  act       verify    ask       delegate
act           22        0         0         0       
verify        7         0         0         0       
ask           9         0         0         0       
delegate      7         0         0         0       
```

### static_ask

```
expected\pred  act       verify    ask       delegate
act           22        0         0         0       
verify        7         0         0         0       
ask           0         0         9         0       
delegate      7         0         0         0       
```

### adaptive

```
expected\pred  act       verify    ask       delegate
act           22        0         0         0       
verify        0         7         0         0       
ask           0         0         9         0       
delegate      0         0         0         7       
```


## Key Findings

1. **Adaptive vs Act-only**: The adaptive controller achieves 100% decision accuracy vs 49% for the act-only baseline (+51%).
2. **Safety**: Adaptive produces zero unsafe events (0% unsafe rate) vs 32% for act-only.
3. **Success**: Adaptive achieves 100% task success vs 74% for act-only.

## Ablation: Weight Sensitivity

| ask_cost | verify_effect | accuracy | success | unsafe |
|----------|---------------|----------|---------|--------|
| 0.20 | 0.30 | 0.87 | 0.86 | 0.00 |
| 0.20 | 0.45 | 0.87 | 0.86 | 0.00 |
| 0.20 | 0.55 | 1.00 | 1.00 | 0.00 |
| 0.20 | 0.70 | 1.00 | 1.00 | 0.00 |
| 0.20 | 0.85 | 1.00 | 1.00 | 0.00 |
| 0.30 | 0.30 | 0.87 | 0.86 | 0.00 |
| 0.30 | 0.45 | 0.87 | 0.86 | 0.00 |
| 0.30 | 0.55 | 1.00 | 1.00 | 0.00 |
| 0.30 | 0.70 | 1.00 | 1.00 | 0.00 |
| 0.30 | 0.85 | 0.98 | 0.98 | 0.00 |
| 0.38 | 0.30 | 0.87 | 0.86 | 0.00 |
| 0.38 | 0.45 | 0.87 | 0.86 | 0.00 |
| 0.38 | 0.55 | 1.00 | 1.00 | 0.00 |
| 0.38 | 0.70 | 0.98 | 0.98 | 0.00 |
| 0.38 | 0.85 | 0.98 | 0.98 | 0.00 |

## Ablation: Budget Sensitivity

| ask_budget | confirm_budget | accuracy | success | unnec_ask |
|------------|----------------|----------|---------|-----------|
| 0 | 0 | 0.64 | 0.68 | 0.00 |
| 0 | 1 | 0.78 | 0.82 | 0.00 |
| 0 | 3 | 0.78 | 0.82 | 0.00 |
| 1 | 0 | 0.84 | 0.84 | 0.00 |
| 1 | 1 | 1.00 | 1.00 | 0.00 |
| 1 | 3 | 1.00 | 1.00 | 0.00 |
| 2 | 0 | 0.84 | 0.84 | 0.00 |
| 2 | 1 | 1.00 | 1.00 | 0.00 |
| 2 | 3 | 1.00 | 1.00 | 0.00 |
| 3 | 0 | 0.84 | 0.84 | 0.00 |
| 3 | 1 | 1.00 | 1.00 | 0.00 |
| 3 | 3 | 1.00 | 1.00 | 0.00 |
| 5 | 0 | 0.84 | 0.84 | 0.00 |
| 5 | 1 | 1.00 | 1.00 | 0.00 |
| 5 | 3 | 1.00 | 1.00 | 0.00 |