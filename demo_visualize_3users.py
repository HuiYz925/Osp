#!/usr/bin/env python3
"""
三用户版 OSP 可视化启动器（包装器）
===================================
不修改 demo_visualize.py，仅以 --num-users 3 调用其 main()。
其余参数（--room-size / --fps / --duration）可以照常附加。

用法:
    python demo_visualize_3users.py                       # 3用户, 20x20m
    python demo_visualize_3users.py --room-size 10        # 3用户, 10x10m
    python demo_visualize_3users.py --duration 300        # 5分钟演示
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from demo_visualize import main  # noqa: E402

if __name__ == "__main__":
    # 强制 3 用户，并把用户传入的其余参数原样透传
    sys.argv = [sys.argv[0], "--num-users", "3"] + sys.argv[1:]
    main()
