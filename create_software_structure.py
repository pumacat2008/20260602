#!/usr/bin/env python3
"""
创建软件结构图并保存为PNG格式
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 创建图形
fig, ax = plt.subplots(figsize=(12, 8))

# 绘制软件结构图

# 主应用层
main_app_rect = patches.Rectangle((0.1, 0.7), 0.8, 0.2, linewidth=2, edgecolor='black', facecolor='lightblue')
ax.add_patch(main_app_rect)
ax.text(0.5, 0.8, '主应用层', ha='center', va='center', fontsize=14, fontweight='bold')

# 核心分析层
core_analysis_rect = patches.Rectangle((0.1, 0.4), 0.8, 0.2, linewidth=2, edgecolor='black', facecolor='lightgreen')
ax.add_patch(core_analysis_rect)
ax.text(0.5, 0.5, '核心分析层', ha='center', va='center', fontsize=14, fontweight='bold')

# 数据存储层
data_storage_rect = patches.Rectangle((0.1, 0.1), 0.8, 0.2, linewidth=2, edgecolor='black', facecolor='lightyellow')
ax.add_patch(data_storage_rect)
ax.text(0.5, 0.2, '数据存储层', ha='center', va='center', fontsize=14, fontweight='bold')

# 主应用层模块
app_modules = [
    ('文件上传模块', 0.2),
    ('小说分析模块', 0.4),
    ('分析结果模块', 0.6),
    ('设置模块', 0.8)
]

for module_name, x in app_modules:
    module_rect = patches.Rectangle((x-0.1, 0.75), 0.18, 0.1, linewidth=1, edgecolor='black', facecolor='white')
    ax.add_patch(module_rect)
    ax.text(x, 0.8, module_name, ha='center', va='center', fontsize=10)

# 核心分析层模块
core_modules = [
    ('文本处理模块', 0.2),
    ('分析算法模块', 0.4),
    ('结果生成模块', 0.6),
    ('工具模块', 0.8)
]

for module_name, x in core_modules:
    module_rect = patches.Rectangle((x-0.1, 0.45), 0.18, 0.1, linewidth=1, edgecolor='black', facecolor='white')
    ax.add_patch(module_rect)
    ax.text(x, 0.5, module_name, ha='center', va='center', fontsize=10)

# 数据存储层模块
data_modules = [
    ('原始小说文件', 0.2),
    ('分析结果文件', 0.4),
    ('图表图像文件', 0.6),
    ('配置文件', 0.8)
]

for module_name, x in data_modules:
    module_rect = patches.Rectangle((x-0.1, 0.15), 0.18, 0.1, linewidth=1, edgecolor='black', facecolor='white')
    ax.add_patch(module_rect)
    ax.text(x, 0.2, module_name, ha='center', va='center', fontsize=10)

# 连接线
for i in range(4):
    x = 0.2 + i*0.2
    plt.plot([x, x], [0.7, 0.6], 'k-')
    plt.plot([x, x], [0.4, 0.3], 'k-')

# 设置坐标轴
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis('off')

# 标题
plt.title('基于自然语言处理技术的中文小说文本分析软件结构图', fontsize=16, fontweight='bold')

# 保存为PNG文件
plt.tight_layout()
plt.savefig('software_structure.png', dpi=300, bbox_inches='tight')
print("软件结构图已保存为 software_structure.png")
