import os
import jieba
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import numpy as np
from collections import Counter
import re
import networkx as nx
import json

# 尝试导入scikit-learn，如果失败则设置标志
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import LatentDirichletAllocation
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# 尝试导入fpdf用于生成PDF
PDF_AVAILABLE = False
try:
    from fpdf import FPDF
    PDF_AVAILABLE = True
except ImportError:
    pass

# 设置matplotlib风格为matlab
plt.style.use('seaborn-v0_8-deep')

# 设置matplotlib中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体字体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 定义文件夹路径
BOOK_DIR = 'book'
WORD_FREQ_DIR = 'static/word_frequency'
WORD_CLOUD_DIR = 'static/word_cloud'
CHARACTER_DIR = 'static/character_analysis'
SENTIMENT_DIR = 'static/sentiment_analysis'
AUTHOR_DIR = 'static/author_analysis'

# 小说文件路径
NOVELS = {
    '平凡的世界': os.path.join(BOOK_DIR, '平凡的世界.txt'),
    '人生': os.path.join(BOOK_DIR, '人生.txt')
}

# 情感词典（简单实现）
POSITIVE_WORDS = set(['好', '喜欢', '爱', '快乐', '幸福', '美丽', '成功', '希望', '光明', '温暖'])
NEGATIVE_WORDS = set(['坏', '讨厌', '恨', '悲伤', '痛苦', '丑陋', '失败', '绝望', '黑暗', '寒冷'])

# 主要人物列表（基于对小说的了解）
CHARACTERS = {
    '平凡的世界': ['孙少平', '孙少安', '田晓霞', '贺秀莲', '田润叶', '孙玉厚', '田福堂', '金波', '金秀'],
    '人生': ['高加林', '刘巧珍', '黄亚萍', '张克南', '高玉德', '刘立本', '马栓']
}

# 人物关系定义（基于对小说的了解）
CHARACTER_RELATIONS = {
    '平凡的世界': {
        ('孙少平', '孙少安'): '兄弟',
        ('孙少平', '田晓霞'): '恋人',
        ('孙少安', '贺秀莲'): '夫妻',
        ('孙少安', '田润叶'): '初恋',
        ('孙少平', '孙玉厚'): '父子',
        ('孙少安', '孙玉厚'): '父子',
        ('田润叶', '田福堂'): '父女',
        ('孙少平', '金波'): '朋友',
        ('孙少平', '金秀'): '朋友'
    },
    '人生': {
        ('高加林', '刘巧珍'): '恋人',
        ('高加林', '黄亚萍'): '恋人',
        ('高加林', '张克南'): '情敌',
        ('高加林', '高玉德'): '父子',
        ('刘巧珍', '刘立本'): '父女',
        ('刘巧珍', '马栓'): '夫妻'
    }
}

def read_novel(file_path):
    """读取小说文件，处理编码问题"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except UnicodeDecodeError:
        try:
            with open(file_path, 'r', encoding='gbk') as f:
                return f.read()
        except UnicodeDecodeError:
            with open(file_path, 'r', encoding='gb18030') as f:
                return f.read()

def segment_text(text):
    """使用jieba进行分词"""
    # 分词
    words = jieba.cut(text)
    # 过滤停用词和单字
    stop_words = set([
        # 助词
        '的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这',
        # 语气词
        '啊', '呀', '呢', '吧', '吗', '哦', '哈', '嘿', '哟', '唉', '呢', '吧', '吗', '啊', '呀', '哦', '哈', '嘿', '哟', '唉',
        # 数量词 - 更全面的数量词列表
        '一', '二', '三', '四', '五', '六', '七', '八', '九', '十', '百', '千', '万', '亿', '个', '只', '条', '张', '件', '台', '辆', '本', '篇', '首', '幅', '次', '回', '遍', '顿', '场', '阵', '群', '堆', '双', '对', '副', '套', '串', '束', '把', '捆', '包', '箱', '桶', '瓶', '罐', '袋', '盒', '盘', '碗', '杯', '盏', '壶', '瓶', '罐', '袋', '盒', '盘', '碗', '杯', '盏', '壶', '斤', '两', '克', '千克', '吨', '米', '厘米', '毫米', '公里', '里', '丈', '尺', '寸', '平方米', '平方分米', '平方厘米', '立方米', '立方分米', '立方厘米', '升', '毫升', '小时', '分钟', '秒', '天', '周', '月', '年', '世纪',
        # 序数词
        '第一', '第二', '第三', '第四', '第五', '第六', '第七', '第八', '第九', '第十', '第十一', '第十二', '第十三', '第十四', '第十五', '第十六', '第十七', '第十八', '第十九', '第二十', '首先', '其次', '最后', '第一点', '第二点', '第三点',
        # 不定数量词
        '一些', '一点', '一些', '一点', '许多', '很多', '不少', '大量', '少量', '个别', '部分', '大部分', '全部', '所有', '一切', '任何', '每一个', '每个', '各个', '每个', '各个', '某', '某个', '某些', '有的', '有些', '有的', '有些',
        # 介词
        '在', '从', '向', '朝', '往', '到', '于', '以', '为', '对', '关于', '对于', '和', '跟', '同', '与', '被', '让', '叫', '使', '把', '将', '由', '通过', '经过', '按照', '依照', '根据', '为了', '为着', '由于', '因为', '自从', '自从', '趁着', '趁着', '沿着', '沿着', '顺着', '顺着', '对着', '对着', '朝着', '朝着', '向着', '向着', '至于', '至于', '关于', '关于',
        # 连词
        '和', '与', '同', '跟', '而', '而且', '并且', '或', '或者', '但', '但是', '然而', '可是', '不过', '虽然', '尽管', '既然', '因为', '所以', '因此', '于是', '如果', '假如', '假设', '要是', '倘若', '即使', '即便', '虽然', '不但', '不仅', '不单', '不只', '不光', '而且', '并且', '甚至', '乃至', '尚且', '何况', '况且', '不管', '无论', '不论', '只要', '只有', '除非', '以便', '以免', '以防', '为了', '为的是', '所以', '因此', '因而', '从而', '于是', '可见', '反正', '横竖', '左右', '无论如何', '不管怎样',
        # 副词
        '很', '太', '非常', '十分', '特别', '尤其', '最', '更', '更加', '越', '越来越', '比较', '相当', '稍微', '略微', '几乎', '简直', '差不多', '大概', '大约', '可能', '也许', '或许', '一定', '必定', '必然', '必须', '应该', '应当', '可以', '能够', '会', '将会', '已经', '曾经', '刚刚', '才', '就', '就要', '马上', '立刻', '顿时', '忽然', '突然', '渐渐', '逐渐', '慢慢', '一直', '总是', '常常', '经常', '有时', '偶尔', '时而', '不时', '偶尔', '时而', '不时', '刚刚', '刚才', '刚刚', '刚才', '已经', '已经', '曾经', '曾经', '从来', '从来', '向来', '向来', '一直', '一直', '始终', '始终', '永远', '永远', '暂时', '暂时', '临时', '临时', '永久', '永久', '长期', '长期', '短期', '短期',
        # 代词
        '我', '你', '他', '她', '它', '我们', '你们', '他们', '她们', '它们', '这', '那', '这些', '那些', '这里', '那里', '这儿', '那儿', '这么', '那么', '这样', '那样', '这么样', '那么样', '多少', '怎样', '怎么样', '什么', '为什么', '怎么', '如何', '谁', '谁', '哪', '哪', '哪里', '哪里', '哪儿', '哪儿', '什么', '什么', '怎么', '怎么', '怎样', '怎样', '如何', '如何',
        # 其他常见停用词
        '可以', '但是', '因为', '所以', '虽然', '然后', '这样', '那样', '自己', '那个', '这个', '时候', '地方', '事情', '问题', '东西', '家伙', '人们', '大家', '别人', '人家', '彼此', '互相', '开始', '结束', '起来', '下去', '进来', '出去', '回来', '回去', '上来', '下去', '进来', '出去', '回来', '回去', '过来', '过去', '起来', '下去', '进来', '出去', '回来', '回去', '过来', '过去'
    ])
    filtered_words = [word for word in words if word not in stop_words and len(word) > 1]
    return filtered_words

def calculate_word_frequency(words):
    """计算词频"""
    return Counter(words)

def generate_word_cloud(word_freq, novel_name):
    """生成词云"""
    # 创建词云
    wc = WordCloud(
        font_path='C:\\Windows\\Fonts\\simhei.ttf',  # 中文黑体字体
        background_color='white',
        max_words=200,
        max_font_size=100,
        width=800,
        height=600
    )
    wc.generate_from_frequencies(word_freq)
    
    # 保存词云
    output_path = os.path.join(WORD_CLOUD_DIR, f'{novel_name}_词云.png')
    plt.figure(figsize=(10, 8))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(f'{novel_name}词云', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    return output_path

def analyze_character_occurrences(text, characters, novel_name):
    """分析人物出场次数"""
    occurrences = {}
    for character in characters:
        occurrences[character] = text.count(character)
    
    # 排序
    sorted_occurrences = sorted(occurrences.items(), key=lambda x: x[1], reverse=True)
    
    # 保存人物出场次数图表
    output_path = os.path.join(CHARACTER_DIR, f'{novel_name}_人物出场次数.png')
    
    characters_list = [item[0] for item in sorted_occurrences[:10]]  # 取前10个
    counts = [item[1] for item in sorted_occurrences[:10]]
    
    plt.figure(figsize=(12, 6))
    plt.bar(characters_list, counts, color='skyblue')
    plt.xlabel('人物', fontsize=12)
    plt.ylabel('出场次数', fontsize=12)
    plt.title(f'{novel_name}人物出场次数统计', fontsize=16)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    return occurrences

def analyze_character_relations(novel_name):
    """分析人物社会关系并生成关系图"""
    import networkx as nx
    
    # 创建人物关系图
    G = nx.Graph()
    
    # 添加人物节点
    characters = CHARACTERS.get(novel_name, [])
    for character in characters:
        G.add_node(character)
    
    # 添加人物关系边
    if novel_name in CHARACTER_RELATIONS:
        for (char1, char2), relation in CHARACTER_RELATIONS[novel_name].items():
            G.add_edge(char1, char2, relation=relation)
    
    # 保存人物关系图
    output_path = os.path.join(CHARACTER_DIR, f'{novel_name}_人物关系图.png')
    
    plt.figure(figsize=(12, 10))
    
    # 使用spring布局
    if len(G.nodes) > 0:
        pos = nx.spring_layout(G, k=0.3, iterations=50)
        
        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_size=3000, node_color='#3498db', alpha=0.8)
        
        # 绘制边
        nx.draw_networkx_edges(G, pos, width=2, edge_color='#7f8c8d')
        
        # 绘制节点标签
        nx.draw_networkx_labels(G, pos, font_size=12, font_weight='bold', font_family='SimHei')
        
        # 绘制边标签（关系）
        edge_labels = nx.get_edge_attributes(G, 'relation')
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=10, font_family='SimHei')
    else:
        # 如果没有人物节点，显示提示信息
        plt.text(0.5, 0.5, '暂无人物关系数据', ha='center', va='center', fontsize=16)
    
    plt.title(f'{novel_name}人物社会关系图', fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    # 保存人物关系文本
    output_text_path = os.path.join(CHARACTER_DIR, f'{novel_name}_人物关系.txt')
    with open(output_text_path, 'w', encoding='utf-8') as f:
        f.write(f'{novel_name}人物社会关系分析\n')
        f.write('=====================\n\n')
        if novel_name in CHARACTER_RELATIONS:
            for (char1, char2), relation in CHARACTER_RELATIONS[novel_name].items():
                f.write(f'{char1} 与 {char2}：{relation}\n')
        else:
            f.write('暂无人物关系数据\n')
    
    return output_path

def analyze_sentiment(words):
    """简单情感分析"""
    positive_count = 0
    negative_count = 0
    
    for word in words:
        if word in POSITIVE_WORDS:
            positive_count += 1
        elif word in NEGATIVE_WORDS:
            negative_count += 1
    
    total = positive_count + negative_count
    if total > 0:
        positive_ratio = positive_count / total
        negative_ratio = negative_count / total
    else:
        positive_ratio = 0
        negative_ratio = 0
    
    return positive_count, negative_count, positive_ratio, negative_ratio

def save_sentiment_analysis(novel_name, positive_count, negative_count, positive_ratio, negative_ratio):
    """保存情感分析结果"""
    output_path = os.path.join(SENTIMENT_DIR, f'{novel_name}_情感分析.png')
    
    labels = ['积极情感', '消极情感']
    sizes = [positive_ratio, negative_ratio]
    colors = ['#4CAF50', '#F44336']
    
    plt.figure(figsize=(8, 6))
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.axis('equal')
    plt.title(f'{novel_name}情感分析', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    # 保存详细数据
    with open(os.path.join(SENTIMENT_DIR, f'{novel_name}_情感分析.txt'), 'w', encoding='utf-8') as f:
        f.write(f'积极情感词数: {positive_count}\n')
        f.write(f'消极情感词数: {negative_count}\n')
        f.write(f'积极情感比例: {positive_ratio:.2f}\n')
        f.write(f'消极情感比例: {negative_ratio:.2f}\n')

def save_word_frequency(word_freq, novel_name):
    """保存词频统计结果"""
    # 排序并取前50个高频词
    sorted_words = word_freq.most_common(50)
    
    # 保存为文本文件
    with open(os.path.join(WORD_FREQ_DIR, f'{novel_name}_词频统计.txt'), 'w', encoding='utf-8') as f:
        for word, count in sorted_words:
            f.write(f'{word}: {count}\n')
    
    # 生成词频图表
    output_path = os.path.join(WORD_FREQ_DIR, f'{novel_name}_词频统计.png')
    words = [item[0] for item in sorted_words[:20]]  # 取前20个
    counts = [item[1] for item in sorted_words[:20]]
    
    plt.figure(figsize=(12, 6))
    plt.barh(words, counts, color='skyblue')
    plt.xlabel('出现次数', fontsize=12)
    plt.ylabel('词语', fontsize=12)
    plt.title(f'{novel_name}高频词统计', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def analyze_novel_theme(text, novel_name):
    """分析小说题材和主题"""
    print(f"开始分析{novel_name}的题材和主题...")
    
    # 题材关键词词典
    theme_keywords = {
        '农村题材': ['农村', '农民', '乡村', '田野', '土地', '庄稼', '农活', '农业', '农村生活', '农民生活'],
        '爱情题材': ['爱情', '恋爱', '恋人', '相爱', '爱情故事', '情感', '感情', '婚姻', '家庭', '爱情线'],
        '成长题材': ['成长', '青春', '青年', '成长历程', '人生经历', '奋斗', '努力', '拼搏', '追求', '理想'],
        '社会题材': ['社会', '社会现实', '社会问题', '社会变迁', '时代', '时代背景', '社会矛盾', '社会现象', '社会关系', '社会发展'],
        '历史题材': ['历史', '历史背景', '历史事件', '历史时期', '历史人物', '历史变迁', '历史进程', '历史发展', '历史故事', '历史场景']
    }
    
    # 统计各题材关键词出现次数
    theme_counts = {}
    for theme, keywords in theme_keywords.items():
        count = 0
        for keyword in keywords:
            count += text.count(keyword)
        theme_counts[theme] = count
    
    # 排序并取前3个主要题材
    sorted_themes = sorted(theme_counts.items(), key=lambda x: x[1], reverse=True)[:3]
    main_themes = [theme[0] for theme in sorted_themes]
    
    # 保存题材分析结果
    output_path = os.path.join(AUTHOR_DIR, f'{novel_name}_题材分析.png')
    
    # 创建题材分析图表
    plt.figure(figsize=(10, 6))
    themes = list(theme_counts.keys())
    counts = list(theme_counts.values())
    plt.bar(themes, counts, color='skyblue')
    plt.xlabel('题材类型', fontsize=12)
    plt.ylabel('关键词出现次数', fontsize=12)
    plt.title(f'{novel_name}题材分析', fontsize=16)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    print(f"{novel_name}主要题材: {', '.join(main_themes)}")
    return main_themes

def analyze_narrative_style(text, novel_name):
    """分析小说叙事风格"""
    print(f"开始分析{novel_name}的叙事风格...")
    
    # 计算对话比例（基于引号数量）
    dialogue_count = text.count('"') // 2
    total_sentences = len(re.findall(r'[。！？]', text))
    dialogue_ratio = dialogue_count / total_sentences if total_sentences > 0 else 0
    
    # 计算句子长度
    sentences = re.split(r'[。！？]', text)
    sentences = [s for s in sentences if s.strip()]
    avg_sentence_length = sum(len(s) for s in sentences) / len(sentences) if sentences else 0
    
    # 计算描写比例（基于描写类关键词）
    description_keywords = ['描写', '描述', '场景', '环境', '景色', '风景', '外貌', '外观', '形象', '形态']
    description_count = 0
    for keyword in description_keywords:
        description_count += text.count(keyword)
    description_ratio = description_count / total_sentences if total_sentences > 0 else 0
    
    # 保存叙事风格分析结果
    output_path = os.path.join(AUTHOR_DIR, f'{novel_name}_叙事风格分析.png')
    
    # 创建叙事风格分析图表
    plt.figure(figsize=(12, 8))
    
    # 子图1: 对话与描写比例
    plt.subplot(2, 2, 1)
    labels = ['对话比例', '描写比例', '其他叙述']
    sizes = [dialogue_ratio, description_ratio, 1 - dialogue_ratio - description_ratio]
    colors = ['#3498db', '#2ecc71', '#95a5a6']
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
    plt.axis('equal')
    plt.title(f'{novel_name}叙事比例分析', fontsize=14)
    
    # 子图2: 句子长度分析
    plt.subplot(2, 2, 2)
    plt.bar(['平均句子长度'], [avg_sentence_length], color='#e74c3c')
    plt.ylabel('字符数', fontsize=12)
    plt.title(f'{novel_name}句子长度分析', fontsize=14)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    print(f"{novel_name}叙事风格: 对话比例={dialogue_ratio:.2f}, 平均句子长度={avg_sentence_length:.2f}")
    return dialogue_ratio, avg_sentence_length, description_ratio

def analyze_language_style(words, novel_name):
    """分析小说语言风格"""
    print(f"开始分析{novel_name}的语言风格...")
    
    # 计算词汇多样性（不同词汇数与总词汇数的比例）
    unique_words = set(words)
    lexical_diversity = len(unique_words) / len(words) if words else 0
    
    # 计算平均词长
    avg_word_length = sum(len(word) for word in words) / len(words) if words else 0
    
    # 计算成语和俗语使用频率（基于简单判断）
    idiom_count = 0
    for word in words:
        if len(word) >= 4 and word.isalpha():
            idiom_count += 1
    idiom_ratio = idiom_count / len(words) if words else 0
    
    # 保存语言风格分析结果
    output_path = os.path.join(AUTHOR_DIR, f'{novel_name}_语言风格分析.png')
    
    # 创建语言风格分析图表
    plt.figure(figsize=(12, 6))
    metrics = ['词汇多样性', '平均词长', '成语使用比例']
    values = [lexical_diversity, avg_word_length, idiom_ratio]
    plt.bar(metrics, values, color=['#3498db', '#2ecc71', '#e74c3c'])
    plt.ylabel('数值', fontsize=12)
    plt.title(f'{novel_name}语言风格分析', fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    print(f"{novel_name}语言风格: 词汇多样性={lexical_diversity:.2f}, 平均词长={avg_word_length:.2f}")
    return lexical_diversity, avg_word_length, idiom_ratio

def analyze_scenes(text, novel_name):
    """分析小说场景"""
    print(f"开始分析{novel_name}的场景...")
    
    # 场景关键词词典
    scene_keywords = {
        '家庭场景': ['家里', '家庭', '家中', '家里人', '家庭成员', '家庭生活', '家庭环境', '家庭氛围', '家庭关系', '家庭矛盾'],
        '学校场景': ['学校', '校园', '教室', '课堂', '学习', '学生', '老师', '同学', '校园生活', '学校环境'],
        '工作场景': ['工作', '职场', '办公室', '工作场所', '职业', '职业生活', '工作环境', '工作内容', '工作压力', '工作关系'],
        '社交场景': ['社交', '社交活动', '社交场合', '朋友', '朋友圈', '社交关系', '社交生活', '社交网络', '社交活动', '社交场合'],
        '自然场景': ['自然', '大自然', '自然风光', '自然环境', '自然景观', '自然现象', '自然景色', '自然世界', '自然力量', '自然规律']
    }
    
    # 统计各场景关键词出现次数
    scene_counts = {}
    for scene, keywords in scene_keywords.items():
        count = 0
        for keyword in keywords:
            count += text.count(keyword)
        scene_counts[scene] = count
    
    # 保存场景分析结果
    output_path = os.path.join(AUTHOR_DIR, f'{novel_name}_场景分析.png')
    
    # 创建场景分析图表
    plt.figure(figsize=(10, 6))
    scenes = list(scene_counts.keys())
    counts = list(scene_counts.values())
    plt.bar(scenes, counts, color='skyblue')
    plt.xlabel('场景类型', fontsize=12)
    plt.ylabel('关键词出现次数', fontsize=12)
    plt.title(f'{novel_name}场景分析', fontsize=16)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    # 找出主要场景
    main_scene = max(scene_counts.items(), key=lambda x: x[1])[0]
    print(f"{novel_name}主要场景: {main_scene}")
    return main_scene

def perform_topic_modeling(text, novel_name, n_topics=5, n_top_words=10):
    """主题建模"""
    print(f"开始对{novel_name}进行主题建模...")
    
    # 分词
    words = segment_text(text)
    
    # 计算词频
    word_freq = Counter(words)
    
    # 简单的主题建模实现（不依赖scikit-learn）
    # 基于词频和关键词相关性
    topics = []
    
    # 主题关键词词典
    topic_keywords = {
        '主题 1': ['生活', '工作', '家庭', '爱情', '人生', '希望', '理想', '奋斗', '努力', '坚持'],
        '主题 2': ['农村', '农民', '土地', '庄稼', '农业', '乡村', '田野', '农村生活', '农民生活', '农村发展'],
        '主题 3': ['城市', '城市生活', '城市发展', '城市建设', '城市文化', '城市环境', '城市居民', '城市工作', '城市教育', '城市交通'],
        '主题 4': ['社会', '社会现实', '社会问题', '社会变迁', '社会发展', '社会矛盾', '社会现象', '社会关系', '社会制度', '社会改革'],
        '主题 5': ['爱情', '婚姻', '家庭', '亲情', '友情', '感情', '情感', '爱情故事', '婚姻生活', '家庭关系']
    }
    
    # 为每个主题计算相关词
    for topic_name, keywords in topic_keywords.items():
        # 找出与主题关键词相关的高频词
        topic_related_words = []
        for word, freq in word_freq.most_common(200):
            # 检查词是否与主题关键词相关
            for keyword in keywords:
                if keyword in word or word in keyword:
                    topic_related_words.append(word)
                    break
            if len(topic_related_words) >= n_top_words:
                break
        
        # 如果相关词不够，添加高频词
        if len(topic_related_words) < n_top_words:
            for word, freq in word_freq.most_common(200):
                if word not in topic_related_words:
                    topic_related_words.append(word)
                    if len(topic_related_words) >= n_top_words:
                        break
        
        # 提取主题ID
        topic_id = int(topic_name.split()[1])
        topics.append((topic_id, topic_related_words))
    
    # 保存主题建模结果
    output_path = os.path.join(AUTHOR_DIR, f'{novel_name}_主题建模.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f'{novel_name}主题建模结果\n')
        f.write('=====================\n\n')
        for topic_id, top_words in topics:
            f.write(f'主题 {topic_id}: {"、".join(top_words)}\n')
    
    print(f"{novel_name}主题建模完成!")
    return topics

def generate_text_summary(text, novel_name, max_sentences=10):
    """文本摘要"""
    print(f"开始生成{novel_name}的文本摘要...")
    
    # 分割句子
    sentences = re.split(r'[。！？]', text)
    sentences = [s.strip() for s in sentences if s.strip()]
    
    # 简单的摘要算法：选择长度适中的句子
    selected_sentences = []
    for sentence in sentences:
        if 20 <= len(sentence) <= 100:
            selected_sentences.append(sentence)
        if len(selected_sentences) >= max_sentences:
            break
    
    # 如果不够，添加其他句子
    if len(selected_sentences) < max_sentences:
        for sentence in sentences:
            if sentence not in selected_sentences:
                selected_sentences.append(sentence)
            if len(selected_sentences) >= max_sentences:
                break
    
    summary = '。'.join(selected_sentences) + '。'
    
    # 保存文本摘要
    output_path = os.path.join(AUTHOR_DIR, f'{novel_name}_文本摘要.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f'{novel_name}文本摘要\n')
        f.write('=====================\n\n')
        f.write(summary)
    
    print(f"{novel_name}文本摘要生成完成!")
    return summary

def perform_entity_recognition(text, novel_name):
    """实体识别"""
    print(f"开始对{novel_name}进行实体识别...")
    
    # 简单的实体识别：基于人物列表和地名关键词
    entities = {}
    
    # 识别人物实体
    if novel_name in CHARACTERS:
        for character in CHARACTERS[novel_name]:
            count = text.count(character)
            if count > 0:
                entities[character] = '人物'
    
    # 识别地名实体
    location_keywords = ['城市', '农村', '乡村', '县城', '省城', '北京', '上海', '西安', '延安', '黄原', '双水村', '石圪节', '原西']
    for location in location_keywords:
        count = text.count(location)
        if count > 0:
            entities[location] = '地名'
    
    # 识别时间实体
    time_patterns = [
        r'\d{4}年', r'\d{2}年', r'\d{4}年\d{1,2}月', r'\d{2}年\d{1,2}月',
        r'春天', r'夏天', r'秋天', r'冬天', r'早晨', r'中午', r'晚上', r'白天', r'夜晚'
    ]
    for pattern in time_patterns:
        matches = re.findall(pattern, text)
        for match in matches:
            entities[match] = '时间'
    
    # 保存实体识别结果
    output_path = os.path.join(AUTHOR_DIR, f'{novel_name}_实体识别.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f'{novel_name}实体识别结果\n')
        f.write('=====================\n\n')
        for entity, entity_type in entities.items():
            f.write(f'{entity}: {entity_type}\n')
    
    print(f"{novel_name}实体识别完成!")
    return entities

def perform_relation_extraction(text, novel_name):
    """关系抽取"""
    print(f"开始对{novel_name}进行关系抽取...")
    
    # 基于人物关系定义进行关系抽取
    relations = []
    
    if novel_name in CHARACTER_RELATIONS:
        for (char1, char2), relation in CHARACTER_RELATIONS[novel_name].items():
            # 检查两个人物是否在文本中同时出现
            if char1 in text and char2 in text:
                relations.append((char1, relation, char2))
    
    # 保存关系抽取结果
    output_path = os.path.join(AUTHOR_DIR, f'{novel_name}_关系抽取.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(f'{novel_name}关系抽取结果\n')
        f.write('=====================\n\n')
        for char1, relation, char2 in relations:
            f.write(f'{char1} {relation} {char2}\n')
    
    print(f"{novel_name}关系抽取完成!")
    return relations

def perform_fine_grained_sentiment_analysis(text, novel_name):
    """细粒度情感分析"""
    print(f"开始对{novel_name}进行细粒度情感分析...")
    
    # 细粒度情感词典
    sentiment_categories = {
        '喜悦': ['喜悦', '快乐', '高兴', '开心', '愉快', '欢乐', '兴奋', '欣喜', '欢喜', '欢快'],
        '悲伤': ['悲伤', '难过', '伤心', '悲痛', '忧伤', '哀伤', '痛苦', '悲痛', '悲哀', '悲戚'],
        '愤怒': ['愤怒', '生气', '恼火', '恼怒', '气愤', '愤怒', '暴怒', '震怒', '愤怒', '气愤'],
        '恐惧': ['恐惧', '害怕', '惧怕', '畏惧', '恐慌', '惊恐', '害怕', '恐惧', '惧怕', '畏惧'],
        '惊讶': ['惊讶', '惊奇', '惊异', '震惊', '吃惊', '惊讶', '惊异', '惊奇', '震惊', '吃惊'],
        '厌恶': ['厌恶', '讨厌', '憎恶', '反感', '嫌弃', '厌恶', '讨厌', '憎恶', '反感', '嫌弃'],
        '焦虑': ['焦虑', '担忧', '忧虑', '不安', '担心', '焦虑', '担忧', '忧虑', '不安', '担心'],
        '期待': ['期待', '期望', '盼望', '希望', '渴望', '期待', '期望', '盼望', '希望', '渴望']
    }
    
    # 统计各情感类别出现次数
    sentiment_counts = {}
    for category, words in sentiment_categories.items():
        count = 0
        for word in words:
            count += text.count(word)
        sentiment_counts[category] = count
    
    # 计算各情感比例
    total = sum(sentiment_counts.values())
    sentiment_ratios = {}
    for category, count in sentiment_counts.items():
        sentiment_ratios[category] = count / total if total > 0 else 0
    
    # 保存细粒度情感分析结果
    output_path = os.path.join(SENTIMENT_DIR, f'{novel_name}_细粒度情感分析.png')
    
    # 创建细粒度情感分析图表
    plt.figure(figsize=(12, 6))
    categories = list(sentiment_counts.keys())
    counts = list(sentiment_counts.values())
    plt.bar(categories, counts, color='skyblue')
    plt.xlabel('情感类别', fontsize=12)
    plt.ylabel('出现次数', fontsize=12)
    plt.title(f'{novel_name}细粒度情感分析', fontsize=16)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    
    # 保存详细数据
    output_text_path = os.path.join(SENTIMENT_DIR, f'{novel_name}_细粒度情感分析.txt')
    with open(output_text_path, 'w', encoding='utf-8') as f:
        f.write(f'{novel_name}细粒度情感分析结果\n')
        f.write('=====================\n\n')
        for category, count in sentiment_counts.items():
            ratio = sentiment_ratios[category]
            f.write(f'{category}: {count}次 ({ratio:.2f})\n')
    
    print(f"{novel_name}细粒度情感分析完成!")
    return sentiment_counts

def save_all_analysis_results(novel_analyses, output_dir='analysis_results'):
    """将所有分析结果保存为JSON格式"""
    print("开始保存所有分析结果...")
    
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 准备保存数据
    save_data = {}
    for novel_name, analysis in novel_analyses.items():
        save_data[novel_name] = {
            'word_freq': dict(analysis['word_freq'].most_common(50)),
            'character_occurrences': analysis['character_occurrences'],
            'sentiment': {
                'positive_count': analysis['sentiment'][0],
                'negative_count': analysis['sentiment'][1],
                'positive_ratio': analysis['sentiment'][2],
                'negative_ratio': analysis['sentiment'][3]
            },
            'themes': analysis['themes'],
            'narrative_style': analysis['narrative_style'],
            'language_style': analysis['language_style'],
            'main_scene': analysis['main_scene'],
            'topics': [{'id': topic[0], 'words': topic[1]} for topic in analysis['topics']],
            'summary': analysis['summary'],
            'entities': analysis['entities'],
            'relations': [{'source': rel[0], 'relation': rel[1], 'target': rel[2]} for rel in analysis['relations']],
            'fine_grained_sentiment': analysis['fine_grained_sentiment']
        }
    
    # 保存为JSON文件
    output_path = os.path.join(output_dir, 'all_analysis_results.json')
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)
    
    print(f"所有分析结果已保存到: {output_path}")
    return output_path

def generate_pdf_report(novel_name, analysis, output_dir='analysis_results'):
    """生成PDF格式的分析报告"""
    if not PDF_AVAILABLE:
        print("fpdf库未安装，无法生成PDF报告")
        return None
    
    print(f"开始生成{novel_name}的PDF分析报告...")
    
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 创建PDF对象
    pdf = FPDF()
    pdf.add_page()
    
    # 设置字体
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, f"{novel_name}分析报告", 0, 1, 'C')
    pdf.ln(10)
    
    # 添加摘要
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "摘要", 0, 1)
    pdf.set_font("Arial", '', 12)
    summary = analysis.get('summary', '无摘要')
    pdf.multi_cell(0, 5, summary)
    pdf.ln(5)
    
    # 添加主题建模
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "主题建模", 0, 1)
    pdf.set_font("Arial", '', 12)
    topics = analysis.get('topics', [])
    for topic in topics:
        pdf.cell(0, 5, f"主题 {topic[0]}: {'、'.join(topic[1])}", 0, 1)
    pdf.ln(5)
    
    # 添加情感分析
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "情感分析", 0, 1)
    pdf.set_font("Arial", '', 12)
    sentiment = analysis.get('sentiment', [0, 0, 0, 0])
    pdf.cell(0, 5, f"积极情感: {sentiment[2]:.2f}", 0, 1)
    pdf.cell(0, 5, f"消极情感: {sentiment[3]:.2f}", 0, 1)
    pdf.ln(5)
    
    # 添加人物出场次数
    pdf.set_font("Arial", 'B', 14)
    pdf.cell(0, 10, "主要人物出场次数", 0, 1)
    pdf.set_font("Arial", '', 12)
    character_occurrences = analysis.get('character_occurrences', {})
    sorted_chars = sorted(character_occurrences.items(), key=lambda x: x[1], reverse=True)[:10]
    for char, count in sorted_chars:
        pdf.cell(0, 5, f"{char}: {count}次", 0, 1)
    pdf.ln(5)
    
    # 保存PDF
    output_path = os.path.join(output_dir, f'{novel_name}_分析报告.pdf')
    pdf.output(output_path)
    
    print(f"PDF分析报告已保存到: {output_path}")
    return output_path

def generate_html_report(novel_name, analysis, output_dir='analysis_results'):
    """生成HTML格式的分析报告"""
    print(f"开始生成{novel_name}的HTML分析报告...")
    
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 准备替换变量
    summary = analysis.get('summary', '无摘要')
    
    # 生成主题HTML
    topics = analysis.get('topics', [])
    topics_html = ''.join([f'<div class="topic"><strong>主题 {topic[0]}:</strong> {"、".join(topic[1])}</div>' for topic in topics])
    
    # 生成情感分析数据
    sentiment = analysis.get('sentiment', [0, 0, 0, 0])
    positive_ratio = sentiment[2]
    negative_ratio = sentiment[3]
    positive_width = f"{positive_ratio*100:.0f}"
    negative_width = f"{negative_ratio*100:.0f}"
    
    # 生成人物出场次数HTML
    character_occurrences = analysis.get('character_occurrences', {})
    characters_html = ''.join([f'<div class="character"><strong>{char}:</strong> {count}次</div>' for char, count in sorted(character_occurrences.items(), key=lambda x: x[1], reverse=True)[:10]])
    
    # 生成细粒度情感分析HTML
    fine_grained_sentiment = analysis.get('fine_grained_sentiment', {})
    sentiment_html = ''.join([f'<div class="character"><strong>{category}:</strong> {count}次</div>' for category, count in fine_grained_sentiment.items()])
    
    # 构建HTML内容（使用replace避免CSS花括号与format冲突）
    html_template = '''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>__NOVEL_NAME__分析报告</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            background-color: #f5f5f5;
            line-height: 1.6;
        }}
        .container {{
            max-width: 1200px;
            margin: 20px auto;
            padding: 20px;
            background-color: white;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
        }}
        h1, h2, h3 {{
            color: #333;
            margin-bottom: 15px;
        }}
        .section {{
            margin-bottom: 30px;
            padding: 20px;
            background-color: #f9f9f9;
            border-radius: 4px;
        }}
        .topic {{
            margin-bottom: 10px;
        }}
        .character {{
            margin-bottom: 5px;
        }}
        .sentiment-bar {{
            height: 20px;
            background-color: #e0e0e0;
            border-radius: 10px;
            overflow: hidden;
            margin: 10px 0;
        }}
        .positive-bar {{
            height: 100%;
            background-color: #4CAF50;
        }}
        .negative-bar {{
            height: 100%;
            background-color: #F44336;
        }}
        .summary {{
            font-size: 14px;
            line-height: 1.8;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>__NOVEL_NAME__分析报告</h1>
        
        <div class="section">
            <h2>摘要</h2>
            <div class="summary">__SUMMARY__</div>
        </div>
        
        <div class="section">
            <h2>主题建模</h2>
            __TOPICS_HTML__
        </div>
        
        <div class="section">
            <h2>情感分析</h2>
            <p>积极情感: __POSITIVE_RATIO__</p>
            <p>消极情感: __NEGATIVE_RATIO__</p>
            <div class="sentiment-bar">
                <div class="positive-bar" style="width: __POSITIVE_WIDTH__%"></div>
                <div class="negative-bar" style="width: __NEGATIVE_WIDTH__%"></div>
            </div>
        </div>
        
        <div class="section">
            <h2>主要人物出场次数</h2>
            __CHARACTERS_HTML__
        </div>
        
        <div class="section">
            <h2>细粒度情感分析</h2>
            __SENTIMENT_HTML__
        </div>
    </div>
</body>
</html>'''
    html_content = (html_template
        .replace('__NOVEL_NAME__', novel_name)
        .replace('__SUMMARY__', summary)
        .replace('__TOPICS_HTML__', topics_html)
        .replace('__POSITIVE_RATIO__', f'{positive_ratio:.2f}')
        .replace('__NEGATIVE_RATIO__', f'{negative_ratio:.2f}')
        .replace('__POSITIVE_WIDTH__', positive_width)
        .replace('__NEGATIVE_WIDTH__', negative_width)
        .replace('__CHARACTERS_HTML__', characters_html)
        .replace('__SENTIMENT_HTML__', sentiment_html)
    )
    
    # 保存HTML文件
    output_path = os.path.join(output_dir, f'{novel_name}_分析报告.html')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"HTML分析报告已保存到: {output_path}")
    return output_path

def save_analysis_summary(novel_analyses, output_dir='analysis_results'):
    """保存分析摘要到文本文件"""
    print("开始保存分析摘要...")
    
    # 确保输出目录存在
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 构建摘要内容
    summary_content = "小说分析摘要报告\n"
    summary_content += "=====================\n\n"
    
    for novel_name, analysis in novel_analyses.items():
        summary_content += f"{novel_name}\n"
        summary_content += "---------------------\n"
        summary_content += f"主题: {', '.join(analysis.get('themes', ['无主题']))}\n"
        summary_content += f"主要场景: {analysis.get('main_scene', '无')}\n"
        summary_content += f"积极情感比例: {analysis.get('sentiment', [0, 0, 0, 0])[2]:.2f}\n"
        summary_content += f"主要人物: {', '.join([char for char, _ in sorted(analysis.get('character_occurrences', {}).items(), key=lambda x: x[1], reverse=True)[:5]])}\n"
        summary_content += "\n"
    
    # 保存摘要文件
    output_path = os.path.join(output_dir, 'analysis_summary.txt')
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(summary_content)
    
    print(f"分析摘要已保存到: {output_path}")
    return output_path

def analyze_author_style(novel_analyses):
    """分析作者写作风格和背景"""
    print("开始分析作者写作风格...")
    print(f"小说分析结果数量: {len(novel_analyses)}")
    print(f"包含的小说: {list(novel_analyses.keys())}")
    
    try:
        # 提取两本小说的分析结果
        pingfan_analysis = novel_analyses['平凡的世界']
        rensheng_analysis = novel_analyses['人生']
        print("成功提取小说分析结果")
        
        # 比较词频
        pingfan_top_words = set([item[0] for item in pingfan_analysis['word_freq'].most_common(30)])
        rensheng_top_words = set([item[0] for item in rensheng_analysis['word_freq'].most_common(30)])
        common_words = pingfan_top_words.intersection(rensheng_top_words)
        print(f"成功计算共同高频词，数量: {len(common_words)}")
        
        # 比较情感分析
        pingfan_positive = pingfan_analysis['sentiment'][2]
        rensheng_positive = rensheng_analysis['sentiment'][2]
        print(f"成功提取情感分析结果: 平凡的世界={pingfan_positive:.2f}, 人生={rensheng_positive:.2f}")
        
        # 保存作者分析结果
        output_path = os.path.join(AUTHOR_DIR, '作者分析.png')
        print(f"准备保存作者分析图表: {output_path}")
        
        # 创建对比图表
        plt.figure(figsize=(14, 8))
        
        # 子图1: 情感分析对比
        plt.subplot(2, 2, 1)
        novels = ['平凡的世界', '人生']
        positive_ratios = [pingfan_positive, rensheng_positive]
        negative_ratios = [1 - pingfan_positive, 1 - rensheng_positive]
        
        bar_width = 0.35
        index = np.arange(len(novels))
        
        plt.bar(index, positive_ratios, bar_width, label='积极情感', color='#4CAF50')
        plt.bar(index + bar_width, negative_ratios, bar_width, label='消极情感', color='#F44336')
        plt.xlabel('小说', fontsize=12)
        plt.ylabel('比例', fontsize=12)
        plt.title('情感分析对比', fontsize=14)
        plt.xticks(index + bar_width/2, novels)
        plt.legend()
        
        # 子图2: 高频词重合度
        plt.subplot(2, 2, 2)
        labels = ['共同高频词', '平凡的世界特有', '人生特有']
        sizes = [len(common_words), len(pingfan_top_words - common_words), len(rensheng_top_words - common_words)]
        colors = ['#3498db', '#9b59b6', '#e67e22']
        
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.axis('equal')
        plt.title('高频词重合度', fontsize=14)
        
        # 子图3: 人物出场次数对比
        plt.subplot(2, 2, 3)
        pingfan_chars = sorted(pingfan_analysis['character_occurrences'].items(), key=lambda x: x[1], reverse=True)[:5]
        rensheng_chars = sorted(rensheng_analysis['character_occurrences'].items(), key=lambda x: x[1], reverse=True)[:5]
        
        pingfan_char_names = [item[0] for item in pingfan_chars]
        pingfan_char_counts = [item[1] for item in pingfan_chars]
        rensheng_char_names = [item[0] for item in rensheng_chars]
        rensheng_char_counts = [item[1] for item in rensheng_chars]
        
        max_chars = max(len(pingfan_chars), len(rensheng_chars))
        x_pos = np.arange(max_chars)
        
        # 确保两个数组长度一致
        pingfan_padded = pingfan_char_counts + [0] * (max_chars - len(pingfan_chars))
        rensheng_padded = rensheng_char_counts + [0] * (max_chars - len(rensheng_chars))
        
        plt.bar(x_pos, pingfan_padded, bar_width, label='平凡的世界', color='#3498db')
        plt.bar(x_pos + bar_width, rensheng_padded, bar_width, label='人生', color='#e67e22')
        plt.xlabel('人物', fontsize=12)
        plt.ylabel('出场次数', fontsize=12)
        plt.title('主要人物出场次数对比', fontsize=14)
        # 使用平凡的世界的人物名作为x轴标签
        pingfan_labels = pingfan_char_names + [''] * (max_chars - len(pingfan_char_names))
        plt.xticks(x_pos + bar_width/2, pingfan_labels)
        plt.legend()
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=300)
        plt.close()
        print(f"成功保存作者分析图表: {output_path}")
        
        # 保存作者分析文本
        output_text_path = os.path.join(AUTHOR_DIR, '作者分析.txt')
        with open(output_text_path, 'w', encoding='utf-8') as f:
            f.write('路遥小说创作特点分析\n')
            f.write('=====================\n\n')
            f.write('1. 共同写作特点:\n')
            f.write('- 关注农村青年的命运和奋斗\n')
            f.write('- 现实主义创作风格\n')
            f.write('- 深刻的社会背景描写\n')
            f.write('- 细腻的人物心理刻画\n')
            common_words_str = ', '.join(common_words)
            f.write(f'- 共同高频词: {common_words_str}\n\n')
            f.write('2. 情感倾向:\n')
            f.write(f'- 平凡的世界积极情感比例: {pingfan_positive:.2f}\n')
            f.write(f'- 人生积极情感比例: {rensheng_positive:.2f}\n\n')
            f.write('3. 创作背景分析:\n')
            f.write('- 改革开放前后的社会变迁\n')
            f.write('- 农村与城市的二元对立\n')
            f.write('- 传统价值观与现代观念的冲突\n')
            f.write('- 个人理想与现实困境的矛盾\n')
            f.write('- 对人性、爱情、友情的深度探讨\n')
        print(f"成功保存作者分析文本: {output_text_path}")
    except Exception as e:
        print(f"分析作者写作风格时出现错误: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""
    # 确保文件夹存在
    for dir_path in [WORD_FREQ_DIR, WORD_CLOUD_DIR, CHARACTER_DIR, SENTIMENT_DIR, AUTHOR_DIR]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
    
    # 分析结果存储
    novel_analyses = {}
    
    # 获取book目录中的所有txt文件
    book_files = [f for f in os.listdir(BOOK_DIR) if f.endswith('.txt')]
    
    # 分析每本小说
    for book_file in book_files:
        novel_name = book_file.replace('.txt', '')
        file_path = os.path.join(BOOK_DIR, book_file)
        print(f'分析小说: {novel_name}')
        
        # 读取小说
        text = read_novel(file_path)
        
        # 分词
        words = segment_text(text)
        
        # 计算词频
        word_freq = calculate_word_frequency(words)
        
        # 生成词云
        generate_word_cloud(word_freq, novel_name)
        
        # 保存词频统计
        save_word_frequency(word_freq, novel_name)
        
        # 分析人物出场次数
        # 如果小说不在CHARACTERS字典中，使用空列表
        characters = CHARACTERS.get(novel_name, [])
        character_occurrences = analyze_character_occurrences(text, characters, novel_name)
        
        # 分析人物社会关系
        analyze_character_relations(novel_name)
        
        # 情感分析
        sentiment = analyze_sentiment(words)
        save_sentiment_analysis(novel_name, *sentiment)
        
        # 题材分析
        themes = analyze_novel_theme(text, novel_name)
        
        # 叙事风格分析
        narrative_style = analyze_narrative_style(text, novel_name)
        
        # 语言风格分析
        language_style = analyze_language_style(words, novel_name)
        
        # 场景分析
        main_scene = analyze_scenes(text, novel_name)
        
        # 主题建模
        topics = perform_topic_modeling(text, novel_name)
        
        # 文本摘要
        summary = generate_text_summary(text, novel_name)
        
        # 实体识别
        entities = perform_entity_recognition(text, novel_name)
        
        # 关系抽取
        relations = perform_relation_extraction(text, novel_name)
        
        # 细粒度情感分析
        fine_grained_sentiment = perform_fine_grained_sentiment_analysis(text, novel_name)
        
        # 存储分析结果
        novel_analyses[novel_name] = {
            'word_freq': word_freq,
            'character_occurrences': character_occurrences,
            'sentiment': sentiment,
            'themes': themes,
            'narrative_style': narrative_style,
            'language_style': language_style,
            'main_scene': main_scene,
            'topics': topics,
            'summary': summary,
            'entities': entities,
            'relations': relations,
            'fine_grained_sentiment': fine_grained_sentiment
        }
        
        print(f'{novel_name}分析完成!')
    
    # 分析作者风格（如果有至少两本小说）
    if len(novel_analyses) >= 2:
        analyze_author_style(novel_analyses)
    
    # 保存分析结果
    save_all_analysis_results(novel_analyses)
    
    # 为每本小说生成HTML报告
    for novel_name, analysis in novel_analyses.items():
        generate_html_report(novel_name, analysis)
        generate_pdf_report(novel_name, analysis)
    
    # 保存分析摘要
    save_analysis_summary(novel_analyses)
    
    print('所有分析任务完成!')

if __name__ == '__main__':
    main()
