import json
import os
import cv2        # 导入 OpenCV 库，用于处理视频读取和视频帧的图像写入
import shutil     # 导入高级文件操作库，用于文件/图像的精确复制
import argparse   # 导入命令行参数解析库
from pathlib import Path  # 导入面向对象的路径处理库
from tqdm import tqdm     # 导入进度条库，用于在终端直观显示批量解码的进度

def parse_args():
    """
    定义并解析命令行输入参数。
    """
    parser = argparse.ArgumentParser(description="Dataset structure preprocessing script")
    # --summary_json: 必填，之前生成的汇总索引 JSON 文件路径
    parser.add_argument("--summary_json", type=str, required=True, help="Path to summary.json")
    # --gen_video_dir: 必填，模型生成的原始规范化视频（或软链接）所在的文件夹
    parser.add_argument("--gen_video_dir", type=str, required=True, help="Path to generated videos (e.g., Genie_agi_out_sort)")
    # --output_base: 最终输出的评测帧数据集根目录（如 eval_root/data）
    parser.add_argument("--output_base", type=str, default="your absolute path", help="Output base directory")
    return parser.parse_args()

def extract_frames(video_path, output_dir):
    """
    核心工具函数：将指定的视频文件（.mp4）解码并拆解为一帧一帧的图片序列。
    video_path: 输入视频的路径
    output_dir: 拆解后的图片序列存放的文件夹
    """
    os.makedirs(output_dir, exist_ok=True) # 创建存放图片的文件夹，如已存在则忽略
    cap = cv2.VideoCapture(str(video_path)) # 初始化 OpenCV 视频捕获对象
    frame_count = 0                         # 初始化帧计数器
    
    while True:
        ret, frame = cap.read() # 逐帧读取视频。ret 为布尔值，代表是否成功读到帧；frame 是当前帧的图像矩阵
        if not ret:
            break               # 如果读到视频末尾或读取失败，则退出循环
            
        # 将帧计数器格式化为固定 5 位宽度的字符串，不足位补零，例如: frame_00000.jpg, frame_00001.jpg
        frame_name = f"frame_{frame_count:05d}.jpg"
        
        # 将当前帧图像数据保存为本地图片文件
        cv2.imwrite(os.path.join(output_dir, frame_name), frame)
        frame_count += 1        # 计数器自增
        
    cap.release() # 释放视频文件流对象，释放内存

def process_item(item, gen_video_dir, output_base):
    """
    核心业务函数：处理 summary.json 中的单个数据项，构建两套标准的目录结构：
    1. 真值数据集目录 (gt_dataset) -> 存放 Prompt、首帧和真值视频帧
    2. 生成数据集目录 (generated_dataset) -> 存放模型生成的视频帧
    """
    # === 1. 从真值路径中动态提取多级唯一标识符（ID） ===
    # 假设 item["gt_path"] 形如: "/.../fixed_scene_task/episode0.mp4"
    gt_video_path = Path(item["gt_path"])
    parts = gt_video_path.parts # 将路径切割为元组形式，例如: ('/', '...', 'fixed_scene_task', 'episode0.mp4')
    
    # 依据索引提取 ID。
    # parts[-5] 拿到任务文件夹名 (如 'fixed_scene_task') 作为 id1
    # parts[-1].split('.')[0] 拿到视频文件名并去掉后缀 (如 'episode0') 作为 id2
    id1, id2 = parts[-5], parts[-1].split('.')[0]
    
    # === 2. 构建真值（Ground Truth）数据集的目录结构 ===
    # 目标路径形态：output_base/gt_dataset/fixed_scene_task/episode0/
    gt_root = Path(output_base) / "gt_dataset" / id1 / id2
    prompt_dir = gt_root / "prompt"  # 存放文本指令和首帧图的目录
    video_dir_gt = gt_root / "video" # 存放真值视频拆解帧的目录
    
    os.makedirs(prompt_dir, exist_ok=True)
    os.makedirs(video_dir_gt, exist_ok=True)
    
    # 2.1 写入文本指令 prompt.txt
    # 检查 json 中的 prompt 是否是列表包裹的，如果是则取第0个元素，否则直接取值
    prompt_content = item["prompt"][0] if isinstance(item["prompt"], list) else item["prompt"]
    with open(prompt_dir / "prompt.txt", "w", encoding="utf-8") as f:
        f.write(prompt_content)
        
    # 2.2 拷贝测试集指定的首帧图，并统一规范命名为 init_frame.png
    src_image = Path(item["image"])
    if src_image.exists():
        shutil.copy2(src_image, prompt_dir / "init_frame.png") # copy2 会尽可能保留原始文件的元数据（如修改时间）
        
    # 2.3 提取并拆解真值视频。如果存在真实 GT 视频，则调用上方的切帧函数
    if gt_video_path.exists():
        extract_frames(gt_video_path, video_dir_gt)

    # === 3. 构建模型生成（Generated）数据集的目录结构 ===
    # WorldArena 规范要求生成的样本通常要放在一个代表候选编号（如 "1"）的子目录下
    # 目标路径形态：output_base/generated_dataset/fixed_scene_task/episode0/1/
    gen_root_1 = Path(output_base) / "generated_dataset" / id1 / id2 / "1"
    video_dir_gen_1 = gen_root_1 / "video" # 存放模型生成的视频拆解帧的目录
    os.makedirs(video_dir_gen_1, exist_ok=True)
    
    # 根据上文解析出的 id1 与 id2，寻找前一步我们已经建立好的规范化生成视频
    # 目标文件名形如：fixed_scene_task_episode0.mp4
    target_gen_video_1 = Path(gen_video_dir)/ f"{id1}_{id2}.mp4"
    
    # 如果该模型生成的视频存在，则对其进行切帧解码，存入刚才创建的 video 目录中
    if target_gen_video_1.exists():
        extract_frames(target_gen_video_1, video_dir_gen_1)
    else:
        # 如果漏掉了某个回合的视频，打印警告
        print(f"Warning: Generated video not found for {id1}_{id2}")


def main():
    """
    主控制流函数。
    """
    args = parse_args()
    
    # 安全性检查：若汇总 JSON 文件不存在，直接报错拦截
    if not os.path.exists(args.summary_json):
        print(f"Error: summary.json not found at {args.summary_json}")
        return

    # 读取汇总索引 JSON 文件
    with open(args.summary_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f">>> Starting preprocessing for {len(data)} items...")
    
    # 遍历 JSON 里的每一项（即每一个 episode 的元数据），并外嵌 tqdm 动态进度条
    for item in tqdm(data):
        try:
            # 执行单项的目录构建与切帧解码
            process_item(item, args.gen_video_dir, args.output_base)
        except Exception as e:
            # 防御性编程：捕获运行中可能产生的各种异常（如某视频损坏导致 OpenCV 报错），
            # 打印错误后继续处理下一个视频，防止因为单个文件损坏导致整个批量任务中途崩溃。
            print(f"Error processing {item.get('gt_path')}: {e}")

    # 打印完成报告
    print(f"\n>>> Preprocessing Complete. Structure saved in: {args.output_base}")

if __name__ == "__main__":
    main()