import json
import platform
import shutil
import subprocess


def run_command(command):
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError:
        return None

    output = result.stdout.strip()
    if result.returncode != 0 or not output:
        return None
    return output


def get_windows_gpus():
    powershell = shutil.which("powershell") or shutil.which("pwsh")
    if not powershell:
        return []

    command = [
        powershell,
        "-NoProfile",
        "-Command",
        (
            "Get-CimInstance Win32_VideoController | "
            "Select-Object Name,AdapterRAM,DriverVersion,VideoProcessor,VideoModeDescription | "
            "ConvertTo-Json"
        ),
    ]
    output = run_command(command)
    if not output:
        return []

    try:
        data = json.loads(output)
    except json.JSONDecodeError:
        return []

    if isinstance(data, dict):
        data = [data]

    gpus = []
    for item in data:
        adapter_ram = item.get("AdapterRAM")
        memory_gb = None
        if isinstance(adapter_ram, int) and adapter_ram > 0:
            memory_gb = round(adapter_ram / 1024 / 1024 / 1024, 2)

        gpus.append(
            {
                "name": item.get("Name"),
                "memory_gb": memory_gb,
                "driver_version": item.get("DriverVersion"),
                "processor": item.get("VideoProcessor"),
                "display_mode": item.get("VideoModeDescription"),
            }
        )
    return gpus


def get_nvidia_smi_gpus():
    if not shutil.which("nvidia-smi"):
        return []

    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,driver_version",
        "--format=csv,noheader",
    ]
    output = run_command(command)
    if not output:
        return []

    gpus = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) >= 3:
            gpus.append(
                {
                    "name": parts[0],
                    "memory_total": parts[1],
                    "driver_version": parts[2],
                }
            )
    return gpus


def print_gpu_info():
    print(f"操作系统: {platform.system()} {platform.release()}")

    windows_gpus = get_windows_gpus() if platform.system() == "Windows" else []
    nvidia_gpus = get_nvidia_smi_gpus()

    if windows_gpus:
        print("\nWindows 检测到的显卡:")
        for index, gpu in enumerate(windows_gpus, start=1):
            print(f"{index}. 名称: {gpu['name']}")
            print(f"   显存: {gpu['memory_gb']} GB" if gpu["memory_gb"] else "   显存: 未知")
            print(f"   驱动版本: {gpu['driver_version']}")
            print(f"   视频处理器: {gpu['processor']}")
            print(f"   显示模式: {gpu['display_mode']}")
    else:
        print("\n未从系统接口读取到显卡信息。")

    if nvidia_gpus:
        print("\nnvidia-smi 检测到的 NVIDIA 显卡:")
        for index, gpu in enumerate(nvidia_gpus, start=1):
            print(f"{index}. 名称: {gpu['name']}")
            print(f"   显存: {gpu['memory_total']}")
            print(f"   驱动版本: {gpu['driver_version']}")
    else:
        print("\n未检测到 nvidia-smi，或当前没有可用的 NVIDIA 显卡信息。")


if __name__ == "__main__":
    print_gpu_info()
