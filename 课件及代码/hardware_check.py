# -*- coding: utf-8 -*-
"""
硬件信息检测脚本（适配高光谱变化检测实验）
功能：查询CPU、GPU、内存、显存等核心硬件参数
适用平台：Windows/Linux/macOS
依赖：需安装psutil、py-cpuinfo、pynvml（仅NVIDIA GPU）
"""
import platform
import psutil
import cpuinfo
import sys
from typing import Dict, Optional

# 尝试导入NVIDIA显卡监控库（仅NVIDIA GPU需要）
try:
    import pynvml

    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False
    print("提示：未安装pynvml库，无法检测NVIDIA GPU信息，仅显示CPU/内存信息")
    print("如需检测NVIDIA GPU，执行：pip install py3nvml")


def get_cpu_info() -> Dict:
    """获取CPU详细信息"""
    cpu_info = cpuinfo.get_cpu_info()
    return {
        "CPU型号": cpu_info.get("brand_raw", "未知"),
        "核心数（物理）": psutil.cpu_count(logical=False),
        "核心数（逻辑）": psutil.cpu_count(logical=True),
        "CPU主频（GHz）": round(cpu_info.get("hz_advertised_raw", 0) / 10 ** 9, 2) if cpu_info.get(
            "hz_advertised_raw") else "未知",
        "架构": cpu_info.get("arch", "未知"),
        "操作系统": f"{platform.system()} {platform.release()} ({platform.machine()})"
    }


def get_memory_info() -> Dict:
    """获取内存（RAM）信息"""
    mem = psutil.virtual_memory()
    return {
        "总内存（GB）": round(mem.total / 1024 ** 3, 2),
        "可用内存（GB）": round(mem.available / 1024 ** 3, 2),
        "内存使用率（%）": round(mem.percent, 1),
        "交换内存（GB）": round(psutil.swap_memory().total / 1024 ** 3, 2)
    }


def get_gpu_info() -> Optional[Dict]:
    """获取GPU（仅NVIDIA）详细信息（显存、型号等）"""
    if not NVML_AVAILABLE:
        return None

    try:
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        gpu_info_list = []

        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            gpu_name = pynvml.nvmlDeviceGetName(handle).decode("utf-8")
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)

            gpu_info = {
                "GPU型号": gpu_name,
                "总显存（GB）": round(mem_info.total / 1024 ** 3, 2),
                "可用显存（GB）": round(mem_info.free / 1024 ** 3, 2),
                "已用显存（GB）": round(mem_info.used / 1024 ** 3, 2),
                "显存使用率（%）": round(mem_info.used / mem_info.total * 100, 1),
                "GPU温度（℃）": pynvml.nvmlDeviceGetTemperature(handle,
                                                              pynvml.NVML_TEMPERATURE_GPU) if pynvml.nvmlDeviceGetTemperature(
                    handle, pynvml.NVML_TEMPERATURE_GPU) != -1 else "未知",
                "驱动版本": pynvml.nvmlSystemGetDriverVersion().decode("utf-8")
            }
            gpu_info_list.append(gpu_info)

        pynvml.nvmlShutdown()
        return {"GPU数量": device_count, "GPU详情": gpu_info_list}

    except Exception as e:
        return {"错误": f"检测GPU失败：{str(e)}"}


def print_hardware_summary():
    """格式化输出所有硬件信息"""
    print("=" * 60)
    print("                硬件信息检测结果（适配高光谱实验）")
    print("=" * 60)

    # 输出CPU信息
    cpu_info = get_cpu_info()
    print("\n【CPU信息】")
    for k, v in cpu_info.items():
        print(f"  {k}: {v}")

    # 输出内存信息
    mem_info = get_memory_info()
    print("\n【内存（RAM）信息】")
    for k, v in mem_info.items():
        print(f"  {k}: {v}")

    # 输出GPU信息
    gpu_info = get_gpu_info()
    print("\n【GPU（仅NVIDIA）信息】")
    if gpu_info is None:
        print("  未检测到NVIDIA GPU（或未安装py3nvml库）")
    elif "错误" in gpu_info:
        print(f"  {gpu_info['错误']}")
    else:
        print(f"  GPU数量: {gpu_info['GPU数量']}")
        for i, gpu in enumerate(gpu_info["GPU详情"]):
            print(f"\n  GPU {i + 1} 详情：")
            for k, v in gpu.items():
                print(f"    {k}: {v}")

    # 输出实验适配建议（基础版）
    print("\n" + "=" * 60)
    print("【高光谱实验适配建议（基础版）】")
    mem_total = mem_info["总内存（GB）"]
    gpu_mem = gpu_info["GPU详情"][0]["总显存（GB）"] if (
                gpu_info and "GPU详情" in gpu_info and gpu_info["GPU详情"]) else 0

    if mem_total < 8:
        print("  ❌ 内存＜8GB：仅建议运行传统算法（SAM/CVA/PCA-CD），选择Indian Pines数据集")
    elif 8 <= mem_total < 16:
        print("  ⚠️  内存8-16GB：可运行轻量深度学习模型（小型UNet），选择Pavia University数据集")
    else:
        print("  ✅ 内存≥16GB：可运行常规深度学习模型，选择Pavia Center/Houston（裁剪版）数据集")

    if gpu_mem < 4:
        print("  ❌ 显存＜4GB：不建议运行深度学习模型，优先用CPU跑传统算法")
    elif 4 <= gpu_mem < 8:
        print("  ⚠️  显存4-8GB：可运行小型深度学习模型（batch_size=2），输入尺寸≤256×256")
    else:
        print("  ✅ 显存≥8GB：可运行主流深度学习模型（ChangeFormer/UNet）")
    print("=" * 60)


if __name__ == "__main__":
    # 检查Python版本
    if sys.version_info < (3, 7):
        print("警告：Python版本建议≥3.7，当前版本：", sys.version)

    # 安装依赖提示（首次运行）
    print("首次运行请先安装依赖：")
    print("pip install psutil py-cpuinfo py3nvml")
    print("\n开始检测硬件信息...\n")

    # 执行检测并输出
    print_hardware_summary()