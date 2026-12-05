# Codex 新任务启动 Prompt

请先完整阅读以下文件，再开始本次任务：

1. `/DATA/sync/xiaoruqi/vla_project/AGENTS.md`：服务器、Slurm、存储和安全规则；
2. `/DATA/sync/xiaoruqi/vla_project/PROJECT_CONTEXT.md`：毕设研究目标、当前阶段、实验路线和数据规范；
3. `/DATA/sync/xiaoruqi/vla_project/README.md`：项目当前安装与运行方式；
4. `notes/` 中最近的实验记录，以及本次任务相关的配置和输出。

请先用几句话说明：

- 当前项目已经完成到哪里；
- 当前里程碑是什么；
- 本次任务怎样服务于该里程碑；
- 哪些内容是已有实现，哪些只是计划或假设。

随后直接开展工作。优先做能产生可验证结果的最小实现，不要在没有实验依据时扩大到 LoRA、Adapter、DINO-WM、ParaX、多模型对比或新的扰动类型。

遵守 `AGENTS.md` 中的服务器规范：登录节点只做轻量检查、编辑、提交任务和查看日志；环境安装、编译、仿真、模型推理、训练和高负载数据处理必须进入 Slurm 计算作业。

实施时请：

1. 检查仓库和相关代码后再设计，不虚构模型 API、动作维度或 checkpoint 兼容性；
2. 使用可复现脚本和配置，不只给临时终端命令；
3. 提供单任务、单 seed、单 episode 的 smoke test；
4. 给出 Slurm 调试与正式运行方式；
5. 完成后实际验证，并更新相关说明或实验记录；
6. 最后报告修改内容、验证方法、输出路径和仍存在的具体风险。

本次具体任务：

> 在这里填写任务。例如：检查当前目录和服务器环境，然后初始化 README、Git 忽略规则、实验日志、环境记录目录，以及第一个 H100 GPU smoke-test Slurm 脚本。暂时不要安装完整 VLA 或 LIBERO。
