import os
import shutil

# 源目录
source_dirs = [
    'word_cloud',
    'word_frequency',
    'character_analysis',
    'sentiment_analysis',
    'author_analysis'
]

# 目标目录
target_dir = 'static'

# 确保目标目录存在
if not os.path.exists(target_dir):
    os.makedirs(target_dir)

# 复制每个目录中的文件
for source_dir in source_dirs:
    # 创建目标子目录
    target_subdir = os.path.join(target_dir, source_dir)
    if not os.path.exists(target_subdir):
        os.makedirs(target_subdir)
    
    # 复制文件
    if os.path.exists(source_dir):
        for file in os.listdir(source_dir):
            if file.endswith(('.png', '.txt')):
                source_file = os.path.join(source_dir, file)
                target_file = os.path.join(target_subdir, file)
                shutil.copy2(source_file, target_file)
                print(f'复制文件: {source_file} -> {target_file}')

print('分析结果复制完成!')