# Music Recommendation System

基于用户历史播放行为构建的多路召回与个性化排序音乐推荐系统。

项目采用 **Embedding 召回、用户画像召回、时间热度召回、GRU 序列召回** 四路召回策略生成候选集，并通过候选池融合与个性化 Learning-to-Rank（LTR）策略完成最终排序预测。

## 1. Project Overview

本项目面向固定用户行为数据集进行音乐推荐实验，目标是在用户历史播放记录基础上预测用户下一阶段更可能感兴趣的音乐。

推荐目标重点关注音乐的：

* Style（风格）
* Mood（情绪）
* Style + Mood 联合命中

整体流程：

```text
User History
     │
     ├───────────────┐
     │               │
     ▼               ▼
Embedding Recall   User Profile Recall
     │               │
     ├───────────────┤
     │               │
     ▼               ▼
Hot-Time Recall    GRU Recall
     │               │
     └───────┬───────┘
             ▼
       Candidate Pool
             │
             ▼
     Feature Construction
             │
             ▼
 Personalized Ranking / LTR
             │
             ▼
      Final Recommendation
```

---

## 2. Recommendation Pipeline

### 2.1 Embedding Recall

使用音乐的风格、情绪及相关文本信息构建歌曲语义表示，并通过预训练的 M3E Embedding 模型生成歌曲向量。

根据用户历史行为形成用户兴趣向量，通过向量相似度完成候选歌曲召回。

主要代码：

```text
embedding/
├── data_build.py
└── m3e_recall.py
```

---

### 2.2 User Profile Recall

根据用户历史播放行为统计其 Style 与 Mood 偏好，构建动态用户画像。

基于用户过去已经发生的行为计算：

* Style 偏好
* Mood 偏好
* Style + Mood 联合偏好
* 历史兴趣分布

并根据用户画像生成候选歌曲。

主要代码：

```text
profile/
└── profile_build.py
```

---

### 2.3 Hot-Time Recall

利用用户行为时间特征与音乐热度信息进行召回。

综合考虑：

* 时间段
* 用户历史行为
* Style / Mood 偏好
* 热门歌曲
* Style + Mood 热门组合

生成时间敏感的候选结果。

主要代码：

```text
hot_time/
├── hot_time_batch_recall.py
└── hot_time_popelar.py
```

---

### 2.4 GRU Sequential Recall

使用 GRU 对用户历史播放序列进行建模。

历史播放序列：

```text
item_1 → item_2 → item_3 → ... → item_t
```

通过 GRU 学习用户兴趣随时间的变化，并预测下一阶段可能感兴趣的歌曲。

主要代码：

```text
GRU/
├── train_gru.py
├── predict_gru.py
└── gru_batch_recall.py
```

GRU 训练与预测采用时间顺序构造样本，当前目标之前的历史行为作为模型输入。

---

## 3. Candidate Pool

四路召回完成后，将不同召回来源产生的歌曲进行统一合并。

```text
Embedding Recall
        │
Profile Recall
        │
Hot-Time Recall
        │
GRU Recall
        │
        ▼
  Candidate Pool
```

候选池主要负责：

* 合并不同召回路线
* 去除重复候选
* 保存召回来源
* 构建候选特征
* 构建训练标签
* 为后续排序阶段提供统一输入

主要代码：

```text
candidate_pool and LRT/
├── build_candidate_pool.py
├── run_full_pipeline.py
└── verify_outputs.py
```

---

## 4. Ranking

候选池构建完成后，对候选歌曲进一步排序。

项目包含多种排序与个性化策略，并根据用户历史行为及验证集表现选择更适合不同用户的推荐方法。

主要考虑的信息包括：

* 不同召回路线得分
* 用户历史兴趣
* Style / Mood
* 最近行为
* 序列转移关系
* 候选歌曲属性
* 用户个性化特征

最终生成 Top-1 或 Top-K 推荐结果。

部分实验结果保存在：

```text
data/rank/v12_robust_auto/
```

例如：

```text
v12_final_predictions.csv
v12_metrics_by_user.csv
v12_run_summary.json
test_method_predictions.csv
target_user_personalized_ltr_predictions.csv
```

---

## 5. Project Structure

```text
music-recommendation-system/
│
├── GRU/
│   ├── gru_batch_recall.py
│   ├── predict_gru.py
│   └── train_gru.py
│
├── embedding/
│   ├── data_build.py
│   └── m3e_recall.py
│
├── hot_time/
│   ├── hot_time_batch_recall.py
│   └── hot_time_popelar.py
│
├── profile/
│   └── profile_build.py
│
├── candidate_pool and LRT/
│   ├── build_candidate_pool.py
│   ├── run_full_pipeline.py
│   └── verify_outputs.py
│
├── data/
│   ├── embedding/
│   ├── rank/
│   └── recall_and_candicate_pool/
│
└── .gitignore
```

> 原始用户播放数据、较大的候选池文件、预训练 M3E 模型以及模型权重未上传至 GitHub。

---

## 6. Data Split

为了保持用户行为的时间顺序，数据按照用户内部时间顺序进行划分。

主要采用：

```text
Train      70%
Validation 15%
Test       15%
```

对于序列预测任务：

```text
过去行为 → 预测当前目标
```

不会直接将当前目标之后的用户行为作为当前预测输入。

---

## 7. Evaluation

项目主要关注 Style 与 Mood 的联合推荐效果。

核心指标包括：

* Style Hit
* Mood Hit
* Joint Style + Mood Hit
* Hit@1
* Recall Metrics
* Per-user Metrics

当前实验主要针对甲方提供的固定业务数据集进行多轮迭代优化。

由于项目目标为固定数据集上的业务指标优化，研发过程中会根据多轮实验结果持续调整召回、排序和用户个性化策略。

因此当前测试结果更适合作为：

```text
Fixed Benchmark Evaluation
```

而不是完全独立、仅执行一次的 Blind Test。

单次模型预测过程中仍按照时间顺序使用历史数据，避免直接使用未来用户行为进行当前预测。

---

## 8. Experimental Result

当前版本在指定用户及有效测试样本上，通过多路召回与个性化排序策略，使 Style + Mood Joint Hit@1 达到约：

```text
70%
```

具体实验结果及用户级指标可参考：

```text
data/rank/v12_robust_auto/
```

其中包含：

```text
v12_final_predictions.csv
v12_metrics_by_user.csv
v12_run_summary.json
all_user_method_validation_board.csv
```

---

## 9. Large Files

为了控制 GitHub 仓库大小，以下内容未上传：

```text
Raw Dataset
M3E Pretrained Model
Large Candidate Pool Files
Large Recall Result Files
Model Checkpoints
Large Embedding Arrays
```

这些文件可以通过项目中的数据处理、召回和训练代码重新生成。

---

## 10. Future Work

后续可以继续完善：

* 完整的数据处理 Pipeline
* Requirements 依赖管理
* 一键运行脚本
* README 实验结果可视化
* 新数据 Blind Test
* Recall@K / NDCG@K 等更多推荐指标
* Transformer / Attention 用户序列建模
* 更完整的 Online Ranking 策略

---

## 11. Tech Stack

```text
Python
PyTorch
GRU
Sentence Embedding
M3E
Multi-Route Recall
Learning to Rank
Personalized Recommendation
```

---

## 12. Disclaimer

本项目主要用于推荐系统实验、算法研究与工程实践。

公开仓库不包含原始用户数据及大型模型文件。
