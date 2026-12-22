# 数据挖掘导论 2026 课程大作业

代码仓库链接：https://github.com/qqz114/data-mining-2026

完成任务 1 至 4 和拓展一（跨模态异常检测）。所有计算均在本地 CPU 进行，不需要预训练权重、GPU 或外部 API。

## 环境与数据

实测为 Windows 64 位、Python 3.14，依赖版本见 requirements.txt。建议使用新的虚拟环境。从课程 DM_2026_Dataset.zip 解压第一层，将其中的 Cluster.zip、Image_Anomaly_Detection.zip、thyroid.zip 和 weather.csv 放在同一目录。三个子压缩包不要再解压或改名。源数据不随代码分发。

## 运行

在代码目录打开 PowerShell。以下路径请换成本机存放上述四个文件的目录。

~~~powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
.\.venv\Scripts\python.exe run.py "D:\data\DM_2026_Dataset"
.\.venv\Scripts\python.exe figures.py "D:\data\DM_2026_Dataset"
~~~

其他系统在相应 Python 环境执行 python run.py /path/to/data 及 python figures.py /path/to/data。若数据位于当前目录，可省略路径参数。输出会覆盖当前目录下 results 的同名文件。固定随机种子 26，硬件及底层库差异可能导致浮点尾数差别。图片缩略图取自课程数据，请勿将原数据或样本图上传公开仓库。

## 复核报告

- run.py 中 cluster 对应表1。cluster.csv 给出真值、无监督原簇和指派后的名称。metrics.json 中 mean/grid 数组顺序为 ACC、ARI、NMI、Silhouette。
- anomaly 对应表2。hazelnut.csv、zipper.csv 中 bad 为真值，tree 为树模型分数，knn 为只用正常样本的距离。异常分数严格大于阈值判为正。
- weather 对应表3。weather.csv 输出目标时刻、实测值、持续性预测、单步和12步回归预测。metrics 中 persist/one/full 依次记录 MAE、RMSE、R²、绝对误差P95；missing 按输入列顺序，n 为训练和测试窗口数。
- thyroid 对应表4、5。thyroid.csv 使用从0开始的测试行号。shared 对应表6和拓展一，三个 *_normal.csv 是对应正常训练集的留一近邻距离。
- 所有检测模型的数组顺序为 ROC-AUC、AP、阈值、Precision、Recall、F1、TN、FP、FN、TP。测试标签仅用于评价和事后误差分析。
- figures.py 按报告图1至图4生成 classes.png、cases.png、forecast.png、roc.png，并打印图2对应的文件名及浓度分组误差。只需生成数值结果时可跳过这一步。
