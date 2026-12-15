
以下示例部署 SCNet-50。切换模型时，请使用同一行的模型名、预训练权重和编译配置。

| `model_name`  | [官方预训练权重](https://github.com/MCG-NKU/SCNet/tree/c0b5bd6aa919c00afb5815b2810e645e6a4a5976#pretrained-models) | FP16 配置                                                                   | INT8 配置                                                                               |
| --------------- | ----------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- |
| `scnet50`     | `scnet50-dc6a7e87.pth`                                                                                          | [torch_scnet50_fp16](./build/torch_scnet50_fp16.yaml)         | [torch_scnet50_int8](./build/torch_scnet50_int8.yaml)                     |

### step.1 获取模型

从 VastModelZOO 仓库根目录开始。下载所选模型的权重，设置 `weights_dir` 为权重所在目录。在安装了 PyTorch 的环境中运行 [torch_export.py](../source_code/torch_export.py)，生成 `workspace/export/scnet50.torchscript`。

```bash
cd cv/classification/scnet

weights_dir=/path/to/weights
arch=scnet50
python ./source_code/torch_export.py --model_name "$arch" --weights_dir "$weights_dir"
```

后续命令均在 `cv/classification/scnet/` 下执行。若更换终端或容器，请重新设置所用变量，并确保容器可访问仓库和数据目录。

### step.2 获取数据集

将验证集按类别 ID 分目录保存，例如 `ILSVRC2012_img_val/n01440764/ILSVRC2012_val_00000293.JPEG`。类别映射见[类别表](../../common/label/imagenet.txt)和[类别字典](../../common/label/imagenet1000_clsid_to_human.txt)。

```bash
val_dir=/path/to/ILSVRC2012_img_val
```

仅编译 INT8 时需要准备校准集。在同一目录下直接放置至少 100 张后缀为 `.JPEG` 的图片。若数据已放在 `workspace/ILSVRC2012_img_calib/`，可跳过下面的软链接命令。

```bash
calib_dir=/path/to/ILSVRC2012_img_calib
ln -sT "$calib_dir" ./ILSVRC2012_img_calib
```

如需复现原始 FP32 精度，在安装了 PyTorch、torchvision 和 tqdm 的环境中运行 [official_eval.py](../source_code/official_eval.py)。默认使用短边缩放，可加 `--resize square` 对齐 VSX 的缩放尺寸。

```bash
python ./source_code/official_eval.py --model_name "$arch" \
  --weights_dir "$weights_dir" --data_dir "$val_dir" --batch_size 32 --device cpu
```

### step.3 模型转换

1. 根据具体模型，修改编译配置

- [torch_scnet50_fp16.yaml](./build/torch_scnet50_fp16.yaml)
- [torch_scnet50_int8.yaml](./build/torch_scnet50_int8.yaml)
> - 编译参数 `backend.type: tvm_vacc`
> - fp16精度: 编译参数 `backend.dtype: fp16`
> - int8精度: 编译参数 `backend.dtype: int8`，需要配置量化数据集和预处理算子

```bash

cd cv/classification/scnet
model=torch_scnet50_fp16
vamc compile "./build_in/build/${model}.yaml"
```

配置使用 `pytorch` 前端和 `tvm_vacc` 后端。编译成功后，`deploy_weights/${model}/` 下会生成 `mod.so`、`mod.json` 和 `mod.params`。

### step.4 模型推理

使用 [classification.py](../../common/vsx/classification.py) 进行单图推理。将 `device` 设为可用板卡的设备 ID，容器内需透传对应的设备节点、`/dev/vastai_dev` 和 `/dev/vatools`。

```bash

device=0
vdsp=../build_in/vdsp_params/torch-scnet-vdsp_params.json
image=/path/to/example.jpg

python ../common/vsx/classification.py \
  --infer_mode sync --file_path "$image" \
  --model_prefix_path "deploy_weights/${model}/mod" \
  --vdsp_params_info "$vdsp" --label_txt ../common/label/imagenet.txt \
  --save_dir "./infer_output/${model}" --device_id "$device"
```

### step.5 性能精度测试

1. **精度评测**

沿用上一步的 `device`、`model` 和 `vdsp`，将 `val_dir` 指向完整验证集。分类脚本以追加方式写入预测，每次评测使用独立目录。每张图有 5 条预测，完整结果应有 250000 行。

```bash
out=$(mktemp -d "./${model}.XXXXXX") &&
python ../common/vsx/classification.py \
  --infer_mode async --batch 1 --file_path "$val_dir" \
  --model_prefix_path "deploy_weights/${model}/mod" \
  --vdsp_params_info "$vdsp" --label_txt ../common/label/imagenet.txt \
  --save_dir "$out" --save_result_txt result.txt --device_id "$device" &&
test "$(wc -l < "$out/result.txt")" -eq 250000 &&
python ../common/eval/eval_topk.py "$out/result.txt" > "$out/topk.txt" &&
cat "$out/topk.txt"
```

2. **性能测试**

使用相同的模型和 VDSP 配置，按单实例、单进程、batch size 为 1 测量吞吐率和延迟。

```bash
vamp -m "deploy_weights/${model}/mod" --vdsp_params "$vdsp" \
  -d "$device" -i 1 -p 1 -b 1 -s '[3,224,224]'
```

<details>
<summary>使用 VAMP 评测精度（可选）</summary>

用 [image2npz.py](../../common/utils/image2npz.py) 生成输入和清单，再用 [vamp_npz_decode.py](../../common/eval/vamp_npz_decode.py) 将输出转换为 Top-5 记录。此流程会额外保存每张图片的输入和输出文件。

```bash
run_dir=$(mktemp -d "./vamp.${model}.XXXXXX") &&
python ../common/utils/image2npz.py --dataset_path "$val_dir" \
  --target_path "$run_dir/input" --text_path "$run_dir/imagenet_npz.txt" &&
vamp -m "deploy_weights/${model}/mod" --vdsp_params "$vdsp" \
  -d "$device" -i 1 -p 1 -b 1 -s '[3,224,224]' \
  --datalist "$run_dir/imagenet_npz.txt" --path_output "$run_dir/output" &&
python ../common/eval/vamp_npz_decode.py "$run_dir/imagenet_npz.txt" \
  "$run_dir/output" "$run_dir/result.txt" ../common/label/imagenet.txt &&
python ../common/eval/eval_topk.py "$run_dir/result.txt"
```

</details>
