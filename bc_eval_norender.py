import os, sys, importlib
ROOT = os.path.dirname(os.path.abspath(__file__))
# 确保项目根目录在 sys.path
sys.path.insert(0, ROOT)

# 导入真实包并注册一个顶层别名 "arm" -> "manipulator_grasp.arm"
_arm_pkg = importlib.import_module("manipulator_grasp.arm")
sys.modules["arm"] = _arm_pkg
# 可选：预加载常用子包，避免个别环境里二次解析
sys.modules["arm.robot"] = importlib.import_module("manipulator_grasp.arm.robot")
sys.modules["arm.geometry"] = importlib.import_module("manipulator_grasp.arm.geometry")
sys.modules["arm.constanst"] = importlib.import_module("manipulator_grasp.arm.constanst")

import argparse
import torch
import numpy as np
from manipulator_grasp.env.ur5_grasp_env import UR5GraspEnv
from bc_train import BCPolicy

def preprocess_obs(obs, device):
    """将 obs 转成 4 通道 (RGB+Depth) Tensor"""
    if obs is None:
        return torch.zeros((1, 4, 256, 256), dtype=torch.float32).to(device)
    rgb = obs["img"].astype(np.float32) / 255.0        # (256,256,3)
    depth = obs["depth"].astype(np.float32)            # (256,256)
    depth = np.expand_dims(depth, axis=2)              # (256,256,1)
    img = np.concatenate([rgb, depth], axis=2)         # (256,256,4)
    img_tensor = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
    return img_tensor

def evaluate(model_path, episodes=5, max_steps=500):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BCPolicy(action_dim=7).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"✅ 模型已加载: {model_path}")
    model.eval()

    env = UR5GraspEnv()

    success_count = 0

    for ep in range(episodes):
        obs = env.reset()
        step_count = 0
        done = False

        while not done and step_count < max_steps:
            img_tensor = preprocess_obs(obs, device)
            with torch.no_grad():
                action = model(img_tensor).cpu().numpy().squeeze()

            obs, reward, done, info = env.step(action)
            step_count += 1

        # 假设用 info["success"] 判定成功率，没有就默认 False
        success = info.get("success", False)
        if success:
            success_count += 1

        print(f"Episode {ep+1}/{episodes} 结束，总步数: {step_count}，成功: {success}")

    env.close()
    print(f"🎯 总成功率: {success_count}/{episodes} ({success_count/episodes*100:.2f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="模型路径 (.pt)")
    parser.add_argument("--episodes", type=int, default=5, help="测试的回合数")
    parser.add_argument("--max_steps", type=int, default=500, help="每回合最大步数")
    args = parser.parse_args()

    evaluate(args.model, episodes=args.episodes, max_steps=args.max_steps)
