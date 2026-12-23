<div align="center">
  <img src="https://socialify.git.ci/ignvex/glyph-api/image?custom_language=Python&font=JetBrains+Mono&language=1&logo=https%3A%2F%2Favatars.githubusercontent.com%2Fu%2F106447147%3Fv%3D4&name=1&owner=1&pattern=Plus&stargazers=1&theme=Light" alt="Glyph API" width="640">
</div>

# Glyph API

基于 FastAPI 和 RapidOCR OpenVINO 的 OCR 服务。支持 JPEG、PNG、WebP，自动调用 Intel 核显或回退至 CPU 推理，返回文字、置信度和坐标。

## Docker 部署

保存为 `compose.yaml`，运行 `docker compose up -d`。

```yaml
services:
  glyph-api:
    image: ghcr.io/ignvex/glyph-api:0.2.0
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

启动后查看容器日志，若输出 `event=ready device=GPU` 及核显型号即表示核显加速已生效。核显共享系统内存，批量处理大量图片且内存充裕时，可将 `OCR_INSTANCES` 设为 `2` 并适当放宽 `mem_limit`（如 `4g`）以重叠 CPU 解码裁剪与核显推理。

### 环境变量

- `OCR_DEVICE` 默认 `AUTO`，优先使用检测到的 Intel `GPU`，不可用时自动回退至 `CPU`。也可显式设为 `CPU`、`GPU`、`GPU.0` 或 `MULTI:GPU,CPU`（核显与 CPU 并行抢占队列）；显式指定的设备不可用时启动直接报错。
- `OCR_CACHE_DIR` 默认为空，不持久化编译缓存。可设为容器内可写路径（如 `/tmp/ov-cache` 或挂载卷）以缓存 OpenVINO 编译产物，加快多实例初始化与容器重启。
- `OCR_INSTANCES` 默认 `1`，常驻实例数。
- `OCR_NUM_THREADS` 默认 `2`，单 CPU 环境为 `1`。每实例 CPU 推理线程数，正整数，不能超过 `os.cpu_count()`。
- `OCR_QUEUE_SIZE` 默认 `8`，等待请求上限，不含正在识别的请求。设为 `0` 时不排队。
- `OCR_QUEUE_TIMEOUT` 默认 `15`，排队超时秒数，支持正小数，不限制已开始的推理。
- `LOG_LEVEL` 默认 `INFO`，支持 `DEBUG`、`INFO`、`WARNING`、`ERROR`。
- `TZ` 为可选时区，例如 `Asia/Shanghai`。

增加实例会增加内存和 CPU/核显占用。服务使用一个 Uvicorn worker，通过 `OCR_INSTANCES` 调整并发。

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
- `413` 文件超过 10 MiB、图片超过 1600 万像素，或任一边超过 8192 像素。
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

`main` 和 `master` 只构建和测试。推送与 `pyproject.toml` 版本一致的 Git 标签后，CI 将通过测试的 amd64 镜像发布到 GHCR。

使用内置 `GITHUB_TOKEN`，需要仓库允许写入 Packages。首次发布后可将镜像设为 Public，私有镜像拉取前需登录 GHCR。Fork 后镜像地址变为 `ghcr.io/<owner>/<repo>`，部署时相应替换。

Git 标签 `v0.1.0` 对应镜像 `ghcr.io/ignvex/glyph-api:0.1.0`，不更新 `latest`。
