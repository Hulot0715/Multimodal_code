# 轻量结果证据

本目录不包含完整 PKL。`automatic/` 是自动主流程的成套小型摘要和逐样本清单；
`human_assisted/` 是历史人工辅助对比记录；`comparison/` 给出两种模式的差异。

`validation_automatic.json` 和 `validation_human_assisted.json` 由迁移时对源项目中
两份完整 PKL 调用当前 `src/problem1/schema.py` 生成。路径参数指向只读源文件，
完整 PKL 未复制到仓库。

不同模式、不同创建时间的数字不得拼接成一次运行。README 中自动主结果的
`1640/1610` 与人工辅助对比的 `1636/1609` 分别来自各自成套结果。
