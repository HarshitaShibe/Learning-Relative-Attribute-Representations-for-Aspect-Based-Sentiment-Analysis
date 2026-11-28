# Data

No dataset is redistributed in this repository. Get the three datasets from their original sources and cite them (see the main README, §10).

## 1. SemEval-2014 Task 4 → this folder

Place the four XML files here:

```
data/
├── Restaurants_Train_v2.xml
├── Restaurants_Test_Gold.xml
├── Laptop_Train_v2.xml
└── Laptops_Test_Gold.xml
```

They come from the official SemEval-2014 Task 4 release (Pontiki *et al.*, 2014), distributed through META-SHARE and the task website. Browser-renamed copies such as `Restaurants_Train_v2 (1).xml` are fixed automatically (`fix_names` in `src/data.py`). After loading, the code checks the expected sizes: 3,602 / 1,120 / 2,313 / 638 aspect terms without *conflict*.

## 2. DimABSA (English) → `external/`

```bash
git clone --depth 1 https://github.com/DimABSA/DimABSA2026 external/DimABSA2026
# used path: external/DimABSA2026/task-dataset/track_a/subtask_1/eng
```

## 3. CompSent-19 → `external/`

```bash
git clone --depth 1 https://github.com/uhh-lt/comparative external/comparative
# used path: external/comparative/Classification/all_data_files
```

`data/*.xml` and `external/` are listed in `.gitignore`, so they are never committed.
