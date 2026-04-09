# Seed Nodes for ComfyUI

这是一个给 ComfyUI 使用的火山引擎豆包多模态节点。

当前提供节点：

- `Doubao Seed Multimodal`

功能说明：

- 支持文本生成
- 支持图片理解
- 支持视频理解
- 图片输入可选
- 视频输入可选
- 输出两个字符串：模型结果、调用日志

## 节点参数

- `model`
  - `Doubao-Seed-2.0-pro`
  - `Doubao-Seed-2.0-lite`（默认）
  - `Doubao-Seed-2.0-mini`
  - `Doubao-Seed-2.0-Code`
- `system_prompt`
  - 内置默认值
- `user_prompt`
  - 默认为空
- `temperature`
- `max_completion_tokens`
- `enable_thinking`
- `image_detail`

## 环境变量

请先设置火山方舟 API Key：

```bash
export ARK_API_KEY="你的火山方舟 API Key"
```

可选自定义 Base URL：

```bash
export ARK_BASE_URL="https://ark.cn-beijing.volces.com/api/v3"
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 说明

- 节点默认调用火山方舟 Chat API 的多模态消息格式。
- `Doubao-Seed-2.0-Code` 由于不同场景下可用的真实模型 ID 可能不同，代码里做了候选模型回退处理。
- 如果没有填写 `user_prompt`，但传入了图片或视频，节点会自动补一条通用分析提示词，避免空请求。
