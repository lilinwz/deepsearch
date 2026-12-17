# MMSeeker 多模态搜索

## 维护范围

覆盖 DeepSearch SDK、命令行和论文复现入口，不涉及服务端路由或前端上传。

## 功能目的

用同一份论文算法处理文本或带有本地图片的单轮问题。

## 可见行为

`main.py --search_mode mmseeker --query "问题"` 输出最终答案。
可重复传入 `--image`。独立示例无需安装 AgentCore。

## 关键代码路径

- `openjiuwen_deepsearch/algorithm/mmseeker/`：推理、提示词、工具和证据管理。
- `openjiuwen_deepsearch/framework/openjiuwen/agent/mmseeker_agent.py`：SDK 适配器。
- `examples/mmseeker/`：独立入口、配置示例与数据构造。

## 核心流程

AgentFactory 根据 search_mode 创建适配器。每次调用独立构造系统，
通过 arun 执行原始推理循环，返回一条 SearchFinalResult JSON。

## 数据契约与依赖

SDK 安装 `.[mmseeker]`，另行安装 Chromium。模型和搜索凭据读取环境变量，
不使用报告工作流的 llm_config。CLI 加载示例目录的 .env。
images 仅接受可信调用方显式传入的本地路径列表。prediction 为答案，
termination 保留原始终止原因。

## 边界与错误处理

不接受报告模板和交互反馈。无效输入或缺少依赖时抛出异常，不回退到其他模式。
推理结束关闭浏览器。默认保存轨迹，可用 SAVE_TRAJECTORY=false 关闭。

## 测试与验证

`python -m pytest tests/mmseeker tests/workflow/test_create_agent.py`
覆盖工厂注册、图像传参、结果结构、轨迹和输入保护。

## 相关文档

[论文复现与 SDK 用法](../../examples/mmseeker/README.md)
