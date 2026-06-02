#!/usr/bin/env python3
"""
测试修复margin错误
"""

import analyze_novels

if __name__ == '__main__':
    print("开始测试水浒传分析...")
    
    # 测试generate_html_report函数
    novel_name = "水浒传"
    
    # 创建一个简单的分析结果字典
    analysis = {
        'summary': '这是水浒传的摘要',
        'topics': [(1, ['宋江', '李逵', '武松', '林冲', '鲁智深', '吴用', '晁盖', '宋江', '李逵', '武松'])],
        'sentiment': [100, 50, 0.67, 0.33],
        'character_occurrences': {'宋江': 100, '李逵': 80, '武松': 70, '林冲': 60, '鲁智深': 50},
        'fine_grained_sentiment': {'喜悦': 20, '悲伤': 10, '愤怒': 15, '恐惧': 5, '惊讶': 8, '厌恶': 3, '焦虑': 7, '期待': 12}
    }
    
    try:
        # 测试generate_html_report函数
        print("测试generate_html_report函数...")
        html_path = analyze_novels.generate_html_report(novel_name, analysis)
        print(f"HTML报告生成成功: {html_path}")
        print("修复成功！")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
