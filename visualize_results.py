import os
import matplotlib.pyplot as plt

# 设置文件夹路径
CHARACTER_DIR = 'character_analysis'
WORD_FREQ_DIR = 'word_frequency'

# 确保图表保存目录存在
CHART_DIR = 'charts'
os.makedirs(CHART_DIR, exist_ok=True)

# 设置matplotlib风格为matlab
plt.style.use('seaborn-v0_8-deep')

# 读取人物出场次数数据
def read_character_data(file_path):
    characters = []
    counts = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if ':' in line:
                    parts = line.strip().split(':')
                    character = parts[0].strip()
                    count = int(parts[1].strip())
                    characters.append(character)
                    counts.append(count)
        return characters, counts
    except Exception as e:
        print(f"读取人物数据失败: {file_path}, 错误: {e}")
        return [], []

# 读取词频数据
def read_word_freq_data(file_path):
    words = []
    freqs = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if ':' in line:
                    parts = line.strip().split(':')
                    word = parts[0].strip()
                    freq = int(parts[1].strip())
                    words.append(word)
                    freqs.append(freq)
        return words, freqs
    except Exception as e:
        print(f"读取词频数据失败: {file_path}, 错误: {e}")
        return [], []

# 生成人物出场次数柱状图
def plot_character_occurrences(novel_name, characters, counts):
    # 只显示前10个人物
    if len(characters) > 10:
        characters = characters[:10]
        counts = counts[:10]
    
    # 创建柱状图
    plt.figure(figsize=(10, 6))
    plt.bar(characters, counts, color='skyblue')
    plt.xlabel('人物')
    plt.ylabel('出场次数')
    plt.title(f'{novel_name} 人物出场次数统计')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # 保存图表
    output_file = os.path.join(CHART_DIR, f"{novel_name}_人物出场次数.png")
    plt.savefig(output_file)
    plt.close()
    print(f"人物出场次数图表已保存到: {output_file}")

# 生成词频柱状图
def plot_word_frequency(novel_name, words, freqs):
    # 只显示前20个词
    if len(words) > 20:
        words = words[:20]
        freqs = freqs[:20]
    
    # 创建柱状图
    plt.figure(figsize=(12, 6))
    plt.bar(words, freqs, color='lightgreen')
    plt.xlabel('词语')
    plt.ylabel('出现次数')
    plt.title(f'{novel_name} 词频统计（前20）')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # 保存图表
    output_file = os.path.join(CHART_DIR, f"{novel_name}_词频统计.png")
    plt.savefig(output_file)
    plt.close()
    print(f"词频统计图表已保存到: {output_file}")

# 主函数
def main():
    print("开始生成可视化图表...")
    
    # 处理《平凡的世界》数据
    print("处理《平凡的世界》数据...")
    character_file = os.path.join(CHARACTER_DIR, "平凡的世界_人物出场次数.txt")
    word_freq_file = os.path.join(WORD_FREQ_DIR, "平凡的世界_词频.txt")
    
    if os.path.exists(character_file):
        characters, counts = read_character_data(character_file)
        if characters and counts:
            plot_character_occurrences("平凡的世界", characters, counts)
    
    if os.path.exists(word_freq_file):
        words, freqs = read_word_freq_data(word_freq_file)
        if words and freqs:
            plot_word_frequency("平凡的世界", words, freqs)
    
    # 处理《人生》数据
    print("处理《人生》数据...")
    character_file = os.path.join(CHARACTER_DIR, "人生_人物出场次数.txt")
    word_freq_file = os.path.join(WORD_FREQ_DIR, "人生_词频.txt")
    
    if os.path.exists(character_file):
        characters, counts = read_character_data(character_file)
        if characters and counts:
            plot_character_occurrences("人生", characters, counts)
    
    if os.path.exists(word_freq_file):
        words, freqs = read_word_freq_data(word_freq_file)
        if words and freqs:
            plot_word_frequency("人生", words, freqs)
    
    print("所有图表生成完成!")

if __name__ == "__main__":
    main()
