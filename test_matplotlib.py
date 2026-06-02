#!/usr/bin/env python3
"""
测试matplotlib是否能正常工作
"""

import matplotlib
print(f"matplotlib版本: {matplotlib.__version__}")
print(f"matplotlib后端: {matplotlib.get_backend()}")

# 测试基本功能
import matplotlib.pyplot as plt
import numpy as np

# 创建一个简单的图表
x = np.linspace(0, 10, 100)
y = np.sin(x)

plt.plot(x, y)
plt.title('测试图表')
plt.xlabel('X轴')
plt.ylabel('Y轴')

# 保存图表而不是显示
plt.savefig('test_plot.png')
print("图表保存成功: test_plot.png")
print("matplotlib测试成功!")