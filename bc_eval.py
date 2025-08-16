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

import torch
import numpy as np
import argparse
from bc_train import BCPolicy  # 复用你训练时的网络结构
from manipulator_grasp.env.ur5_grasp_env import UR5GraspEnv

def preprocess_obs(obs):
    img = obs["img"].astype(np.float32) / 255.0
    depth = obs["depth"].astype(np.float32)
    depth = np.expand_dims(depth, axis=-1)
    img_depth = np.concatenate([img, depth], axis=-1)
    img_depth = np.transpose(img_depth, (2, 0, 1))
    return torch.tensor(img_depth, dtype=torch.float32).unsqueeze(0)

def evaluate(model_path, episodes=5, render=False,
             frame_skip=10, max_joint_vel=1.2, action_scale=1.0, min_speed=0.02):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = BCPolicy(action_dim=7).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"✅ 模型已加载: {model_path}")

    env = UR5GraspEnv()

    success_count = 0
    for ep in range(episodes):
        obs = env.reset(render_viewer=render)
        done = False
        step_count = 0
        while not done:
            img_depth = preprocess_obs(obs).to(device)
            with torch.no_grad():
                raw = model(img_depth).cpu().numpy().flatten()

            # 将网络输出视为 '目标关节位置'（radians）
            # 如果训练时动作是 joint angles，直接使用 raw[:6]
            target_joint_positions = raw[:6]

            # 若你的模型输出是归一化或不同尺度，需要在这里做反归一化
            # 比如: target_joint_positions = target_joint_positions * std + mean
            action = np.concatenate([target_joint_positions, [raw[6] if raw.size > 6 else 0.0]])

            # 调用 env.step，使用 control_mode="pos"，内部会做 PD -> vel
            obs, reward, done, info = env.step(
                action,
                control_mode="pos",
                frame_skip=frame_skip,
                max_joint_vel=max_joint_vel,
                action_scale=action_scale,
                min_speed=min_speed,
                render_viewer=render,
                render_interval=10
            )

            step_count += 1

            # optional: log for debug early steps
            if step_count < 5:
                print(f"[Ep{ep+1} Step{step_count}] q_current: {info.get('q')}, target: {target_joint_positions}")

            if info.get("success", False):
                success_count += 1
                print(f"Episode {ep+1} success at step {step_count}")
                break

            # optional termination if too long
            if step_count >= 2000:
                print("Reached max steps for episode")
                break

        print(f"🎯 Episode {ep+1} 结束，总步数: {step_count}")

    env.close()
    print(f"📊 成功率: {success_count}/{episodes} = {success_count/episodes*100:.1f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="bc_policy_large1.pt")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--frame_skip", type=int, default=10)
    parser.add_argument("--max_joint_vel", type=float, default=1.2)
    parser.add_argument("--action_scale", type=float, default=1.0)
    parser.add_argument("--min_speed", type=float, default=0.02)
    args = parser.parse_args()
    evaluate(args.model, episodes=args.episodes, render=args.render,
             frame_skip=args.frame_skip, max_joint_vel=args.max_joint_vel,
             action_scale=args.action_scale, min_speed=args.min_speed)