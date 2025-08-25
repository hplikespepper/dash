import torch
import os
import sys

# 确保可以导入 TemporalData，如果脚本不在项目的根目录，可能需要调整 sys.path
# 假设您的 HiVT 根目录是 'hitvt/'
script_dir = os.path.dirname(__file__)
project_root = os.path.abspath(os.path.join(script_dir, '.')) 
print(f"项目根目录: {project_root}")

# 将项目根目录添加到 Python 路径，以便导入 TemporalData
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 尝试从 utils.py 导入 TemporalData
try:
    from utils import TemporalData
except ImportError:
    print("无法导入 TemporalData。请确保您的脚本位于 HiVT 项目根目录下，或者 sys.path 配置正确。")
    print("如果 TemporalData 不在 utils.py 中，请根据实际情况修改导入路径。")
    sys.exit(1)

def check_dynamic_radii(file_path):
    """
    加载 .pt 文件并检查其是否包含 'dynamic_radii' 属性。
    """
    if not os.path.exists(file_path):
        print(f"错误：文件不存在于 {file_path}")
        return

    print(f"正在加载文件：{file_path} 以检查 dynamic_radii 属性...")
    try:
        data = torch.load(file_path)
        
        if isinstance(data, TemporalData):
            print("\n文件加载成功！数据类型为 TemporalData。")
            if hasattr(data, 'dynamic_radii'):
                print(f"✅ 找到 'dynamic_radii' 属性！")
                print(f"   - 形状: {data.dynamic_radii.shape}")
                print(f"   - 数据类型: {data.dynamic_radii.dtype}")
                # 您可以打印一些数据示例以进一步确认
                print(f"   - 部分数据速度: {data.velocities[:5]}")  # 假设 dynamic_radii 是一个张量
                print(f"   - 部分数据半径: {data.dynamic_radii[:5]}") 
            else:
                print(f"❌ 未在 TemporalData 对象中找到 'dynamic_radii' 属性。")
        else:
            print(f"\n加载的数据类型不是 TemporalData ({type(data)})，无法检查 'dynamic_radii' 属性。")

    except Exception as e:
        print(f"加载文件时发生错误：{e}")

if __name__ == "__main__":
    # 使用方法：在命令行中运行：python your_script_name.py /path/to/your_file.pt
    # 例如：python check_dynamic_radii.py /path/to/dataset_root/train/processed/123456789.pt

    if len(sys.argv) < 2:
        print("use: python check_dynamic_radii.py <path_to_pt_file>")
        sys.exit(1)

    pt_file_path = sys.argv[1]
    print(f"检查文件: {pt_file_path}")
    check_dynamic_radii(pt_file_path)