# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch

from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path, parse_env_cfg

# PLACEHOLDER: Extension template (do not remove this comment)


def main():
    """Play with RSL-RL agent."""
    # parse configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
    import os as _os, ast as _ast
    if _os.environ.get("STAIRS_ONLY"):  # same stairs-only terrain as train_stairs.py
        _g = env_cfg.scene.terrain.terrain_generator
        _g.sub_terrains = {k: v for k, v in _g.sub_terrains.items() if k in ("pyramid_stairs", "pyramid_stairs_inv")}
        for _v in _g.sub_terrains.values(): _v.proportion = 0.5; _v.step_height_range = (0.02, 0.12); _v.step_width = 0.3
    if _os.environ.get("VIEW_NODEBUG"):  # hero stills: hide command arrows and goal frames
        for _n in dir(env_cfg.commands):
            _c = getattr(env_cfg.commands, _n, None)
            if hasattr(_c, "debug_vis"): _c.debug_vis = False
    if _os.environ.get("VIEW_RES"):  # HD recording: VIEW_RES="1920,1080"
        env_cfg.viewer.resolution = tuple(int(v) for v in _os.environ["VIEW_RES"].split(","))
    if _os.environ.get("VIEW_EYE"):  # close-up camera: VIEW_EYE="x,y,z" VIEW_LOOK="x,y,z" VIEW_ORIGIN=asset_root|env
        env_cfg.viewer.eye = tuple(float(v) for v in _os.environ["VIEW_EYE"].split(","))
        env_cfg.viewer.lookat = tuple(float(v) for v in _os.environ["VIEW_LOOK"].split(","))
        env_cfg.viewer.origin_type = _os.environ.get("VIEW_ORIGIN", "env")
        env_cfg.viewer.env_index = int(_os.environ.get("VIEW_ENV", "0"))
        if env_cfg.viewer.origin_type == "asset_root":
            env_cfg.viewer.asset_name = "robot"
        if env_cfg.viewer.origin_type == "asset_body":  # VIEW_ORIGIN=asset_body VIEW_BODY=panda_hand: the view follows that link (position only)
            env_cfg.viewer.asset_name = "robot"; env_cfg.viewer.body_name = _os.environ.get("VIEW_BODY", "panda_hand")

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", args_cli.task)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if os.environ.get("VIEW_SKIN") or os.environ.get("VIEW_LIGHT"):
        # VIEW_SKIN="r,g,b[,metallic,roughness]" recolours the robot; VIEW_LIGHT="scale[,r,g,b]" scales and tints dome/distant lights
        try:
            import omni.usd
            from pxr import Gf, Sdf, UsdLux, UsdShade
            _stage = omni.usd.get_context().get_stage()
            if os.environ.get("VIEW_SKIN"):
                _v = [float(x) for x in os.environ["VIEW_SKIN"].split(",")]
                _m = UsdShade.Material.Define(_stage, "/World/Looks/skin"); _sh = UsdShade.Shader.Define(_stage, "/World/Looks/skin/shader")
                _sh.CreateIdAttr("UsdPreviewSurface")
                _sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*_v[:3]))
                _sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(_v[3] if len(_v) > 3 else 0.2)
                _sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(_v[4] if len(_v) > 4 else 0.4)
                _m.CreateSurfaceOutput().ConnectToSource(_sh.ConnectableAPI(), "surface")
                _n = 0
                for _p in _stage.Traverse():
                    _s = str(_p.GetPath())
                    if _s.startswith("/World/envs/env_") and _s.count("/") == 4 and _s.endswith("/Robot"):
                        UsdShade.MaterialBindingAPI.Apply(_p).Bind(_m, UsdShade.Tokens.strongerThanDescendants); _n += 1
                print(f"[look] skin applied to {_n} robot prims", flush=True)
            if os.environ.get("VIEW_LIGHT"):
                _l = [float(x) for x in os.environ["VIEW_LIGHT"].split(",")]; _n = 0
                for _p in _stage.Traverse():
                    if _p.IsA(UsdLux.DomeLight) or _p.IsA(UsdLux.DistantLight):
                        _i = _p.GetAttribute("inputs:intensity")
                        if _i and _i.Get() is not None: _i.Set(float(_i.Get()) * _l[0]); _n += 1
                        if len(_l) >= 4: _p.GetAttribute("inputs:color").Set(Gf.Vec3f(*_l[1:4]))
                print(f"[look] light scaled x{_l[0]} on {_n} lights", flush=True)
        except Exception as _e:
            print(f"[look] skin/light not applied: {_e}", flush=True)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    ppo_runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    ppo_runner.load(resume_path)

    # obtain the trained policy for inference
    policy = ppo_runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = ppo_runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = ppo_runner.alg.actor_critic

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, ppo_runner.obs_normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(
        policy_nn, normalizer=ppo_runner.obs_normalizer, path=export_model_dir, filename="policy.onnx"
    )

    dt = env.unwrapped.step_dt

    # reset environment
    obs, _ = env.get_observations()
    timestep = 0
    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, _, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
