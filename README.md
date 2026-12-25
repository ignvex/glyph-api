<div align="center">
  <img src="https://socialify.git.ci/ignvex/glyph-api/image?custom_language=Python&font=JetBrains+Mono&language=1&logo=https%3A%2F%2Favatars.githubusercontent.com%2Fu%2F106447147%3Fv%3D4&name=1&owner=1&pattern=Plus&stargazers=1&theme=Light" alt="Glyph API" width="640">
</div>

# Glyph API

基于 FastAPI 和 RapidOCR OpenVINO 的 OCR 服务。支持 JPEG、PNG、GIF、WebP（多帧只识别第 0 帧），自动调用 Intel 核显或回退至 CPU 推理，返回文字、置信度和坐标。

## Docker 部署

保存为 `compose.yaml`，运行 `docker compose up -d`。

```yaml
services:
  glyph-api:
    image: ghcr.io/ignvex/glyph-api:0.2.1
    container_name: glyph-api
    restart: unless-stopped
    ports:
      - "8000:8000"
    environment:
      OCR_DEVICE: AUTO
      OCR_INSTANCES: "1"
      OCR_NUM_THREADS: "2"
      OCR_QUEUE_SIZE: "8"
      OCR_QUEUE_TIMEOUT: "15"
      LOG_LEVEL: INFO
      TZ: Asia/Shanghai
    cpus: 2.0
    mem_limit: 2g
    cpu_shares: 256
    logging:
      driver: json-file
      options:
        max-size: "10m"
        max-file: "3"
```

无需挂载模型或日志目录。Unraid 等面板填写同样的镜像、端口和环境变量即可，容器端口为 `8000`。接口文档位于 <http://localhost:8000/docs>。

上面的配置限制容器使用 2 CPU、2 GB 内存，日志最多保留 3 个文件。更新镜像运行以下命令。

```sh
docker compose pull
docker compose up -d
```

升级前先修改 `image` 中的版本号。

### Intel 核显加速（Linux / Unraid）

镜像已内置 Intel OpenCL 运行时驱动（支持 12/13/14 代酷睿 Iris Xe / UHD 等核显，如 i5-13500H）。默认 `OCR_DEVICE=AUTO` 会在检测到可用 Intel 核显时自动启用 `GPU` 推理，未挂载设备或驱动初始化失败时自动回退至 `CPU`。

容器以非 root 用户 `10001:10001` 运行，挂载 `/dev/dri` 时需同时附加宿主机渲染设备所属组的数字 GID。先在宿主机或 Unraid 终端查询 GID：

```sh
stat -c '%g' /dev/dri/renderD128
```

- **Docker Compose**：在 `compose.yaml` 的服务下增加 `devices` 与 `group_add`（将 `18` 替换为上一步查到的 GID）：

  ```yaml
  devices:
    - /dev/dri:/dev/dri
  group_add:
    - "18"
  ```

- **Unraid 面板**：编辑容器并开启右上角 **Advanced View**，在 **Extra Parameters** 中填入（将 `18` 替换为实际查到的 GID）：

  ```text
  --device=/dev/dri --group-add 18
  ```

启动后查看容器日志，若输出 `event=ready device=GPU` 及核显型号即表示核显加速已生效。

### 环境变量

- `OCR_DEVICE` 默认 `AUTO`，优先使用检测到的 Intel `GPU`，不可用时自动回退至 `CPU`。也可显式设为 `CPU`、`GPU`、`GPU.0` 或 `MULTI:GPU,CPU`（核显与 CPU 并行抢占队列）；显式指定的设备不可用时启动直接报错。
- `OCR_CACHE_DIR` 默认为空，不持久化编译缓存。可设为容器内可写路径（如 `/tmp/ov-cache` 或挂载卷）以缓存 OpenVINO 编译产物，加快容器重启。
- `OCR_INSTANCES` 固定为 `1`，其他值会导致启动失败。
- `OCR_NUM_THREADS` 默认 `4`，CPU 推理线程数。上面的 2 CPU 示例显式设为 `2`。
- `OCR_NUM_STREAMS` 默认 `1`，CPU 推理流数。CPU 使用 `LATENCY`，启动时尝试将 `CPU_RUNTIME_CACHE_CAPACITY` 设为 `20`，不支持时记录警告并使用插件默认值。
- `OCR_QUEUE_SIZE` 默认 `8`，等待请求上限，不含正在识别的请求。设为 `0` 时不排队。
- `OCR_QUEUE_TIMEOUT` 默认 `15`，排队超时秒数，支持正小数，不限制已开始的推理。
- `LOG_LEVEL` 默认 `INFO`，支持 `DEBUG`、`INFO`、`WARNING`、`ERROR`。
- `TZ` 为可选时区，例如 `Asia/Shanghai`。

服务使用一个 Uvicorn worker 和一个专用线程串行解码、推理。镜像通过 jemalloc 回收空闲页。长短边比超过 3.5 且长边超过 2048 像素时，沿长边每 1600 像素切片，相邻片重叠 120 像素，按原图坐标合并重叠框。单次送入 OCR 的图像最长边限制为 1920 像素。

## CPU 内存回归

在 Linux 项目环境运行 `python scripts/bench_mem.py`。要复现镜像分配器设置，可先导出以下变量。

```sh
export LD_PRELOAD="$(dpkg-query -L libjemalloc2 | grep '/libjemalloc.so.2$')"
export MALLOC_CONF=background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:0
export MALLOC_ARENA_MAX=2 MALLOC_TRIM_THRESHOLD_=65536
```

脚本按固定随机种子混合生成 200 张普通图、20 张 720×10000 长图和 10 张多帧 GIF，直接调用服务推理逻辑。每 20 次报告当前 RSS（MiB），长图推理期间每 5 ms 采样一次，可能遗漏短峰值。跳过前 50 次后，若末 40 次与首 40 次的均值差超过 128 MiB 且线性斜率超过 0.5 MiB/次，或进程全程 RSS 峰值超过 2560 MiB，脚本以非零状态退出。

## API

```sh
curl http://localhost:8000/health
curl -i -F 'file=@image.png' http://localhost:8000/ocr
```

识别结果中，`text` 按行拼接，`box` 是原图像素坐标。未识别到文字时返回 `{"text":"","lines":[]}`。

```json
{
  "text": "HELLO",
  "lines": [
    {
      "text": "HELLO",
      "score": 0.9992,
      "box": [[20, 22], [264, 22], [264, 104], [20, 104]]
    }
  ]
}
```

服务没有鉴权。对外开放时请配置访问控制，并在反向代理限制请求体大小。服务内的文件大小检查发生在表单解析后。

### 错误响应

- `400` 图片无效，或长短边之比超过 50。
- `413` 文件超过 10 MiB 或图片超过 1600 万像素。
- `422` 缺少文件字段 `file` 或字段类型错误。
- `503 queue_full` 队列已满。
- `503 queue_timeout` 排队超时。
- `500 OCR failed` 推理异常。

`503` 附带 `Retry-After: 1`。`X-Request-ID` 对应日志中的 `request_id`，耗时字段 `wait_ms`、`run_ms` 分别表示排队和处理时间。

`/health` 仅检查 HTTP 服务是否可用，无法判断推理是否卡住。

## 开发

使用 Python 3.11 和 [uv](https://docs.astral.sh/uv/)。

```sh
uv venv --python 3.11
uv pip install -r pyproject.toml
.venv/bin/python smoke.py
.venv/bin/uvicorn main:app --port 8000 --workers 1 --no-access-log
```

## 镜像发布

推送默认分支或正式 Git 标签（如 `v0.2.1`）时，CI 构建 amd64 镜像，冒烟测试和健康检查通过后将同一镜像发布为 `ghcr.io/ignvex/glyph-api:0.2.1` 和 `ghcr.io/ignvex/glyph-api:latest`。版本号来自 `pyproject.toml`，Git 标签必须与其一致。默认分支在版本号未变时会覆盖同名版本镜像。需要固定构建时请使用镜像摘要。

使用内置 `GITHUB_TOKEN`，需要仓库允许写入 Packages。首次发布后可将镜像设为 Public，私有镜像拉取前需登录 GHCR。Fork 后镜像地址变为 `ghcr.io/<owner>/<repo>`，部署时相应替换。
