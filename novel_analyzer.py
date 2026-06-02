#!/usr/bin/env python3
"""
小说分析系统 - 本地可视化窗口应用
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import analyze_novels
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import json

class NovelAnalyzer:
    def __init__(self, root):
        self.root = root
        self.root.title("基于自然语言处理技术的中文小说文本分析软件")
        self.root.geometry("1000x700")
        self.root.resizable(True, True)
        
        # 确保必要的目录存在
        self.ensure_directories()
        
        # 创建主框架
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 创建标签页
        self.notebook = ttk.Notebook(self.main_frame)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # 初始化变量
        self.novel_var = tk.StringVar()
        self.result_novel_var = tk.StringVar()
        
        # 创建各个标签页
        self.create_upload_tab()
        self.create_analysis_tab()
        self.create_results_tab()
        self.create_settings_tab()
        
        # 最后刷新小说列表
        self.refresh_novel_list()
        
    def ensure_directories(self):
        """确保必要的目录存在"""
        directories = ['book', 'analysis_results', 'static', 'static/word_cloud', 
                      'static/word_frequency', 'static/character_analysis', 
                      'static/sentiment_analysis', 'static/author_analysis']
        for directory in directories:
            if not os.path.exists(directory):
                try:
                    os.makedirs(directory)
                    print(f"创建目录成功: {directory}")
                except Exception as e:
                    print(f"创建目录失败: {directory}, 错误: {str(e)}")
                    # 继续执行，不中断程序
    
    def create_upload_tab(self):
        """创建文件上传标签页"""
        upload_tab = ttk.Frame(self.notebook)
        self.notebook.add(upload_tab, text="文件上传")
        
        # 上传区域
        upload_frame = ttk.LabelFrame(upload_tab, text="上传小说", padding="10")
        upload_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 上传按钮
        upload_button = ttk.Button(upload_frame, text="选择文件", command=self.upload_file)
        upload_button.pack(pady=20)
        
        # 已上传文件列表
        self.file_list = tk.Listbox(upload_frame, width=80, height=10)
        self.file_list.pack(fill=tk.BOTH, expand=True, pady=10)
        
        # 删除按钮
        delete_button = ttk.Button(upload_frame, text="删除选中文件", command=self.delete_file)
        delete_button.pack(pady=10)
        
        # 刷新文件列表
        self.refresh_file_list()
    
    def create_analysis_tab(self):
        """创建分析标签页"""
        analysis_tab = ttk.Frame(self.notebook)
        self.notebook.add(analysis_tab, text="小说分析")
        
        # 分析设置
        analysis_frame = ttk.LabelFrame(analysis_tab, text="分析设置", padding="10")
        analysis_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 小说选择
        ttk.Label(analysis_frame, text="选择小说:").pack(anchor=tk.W, pady=5)
        self.novel_var = tk.StringVar()
        self.novel_combobox = ttk.Combobox(analysis_frame, textvariable=self.novel_var, width=50)
        self.novel_combobox.pack(anchor=tk.W, pady=5)
        
        # 分析选项
        ttk.Label(analysis_frame, text="分析选项:").pack(anchor=tk.W, pady=5)
        
        self.analysis_options = {
            "词频分析": tk.BooleanVar(value=True),
            "词云生成": tk.BooleanVar(value=True),
            "人物分析": tk.BooleanVar(value=True),
            "情感分析": tk.BooleanVar(value=True),
            "主题建模": tk.BooleanVar(value=True),
            "实体识别": tk.BooleanVar(value=True),
            "关系抽取": tk.BooleanVar(value=True),
            "文本摘要": tk.BooleanVar(value=True),
            "细粒度情感分析": tk.BooleanVar(value=True),
            "叙事风格分析": tk.BooleanVar(value=True),
            "语言风格分析": tk.BooleanVar(value=True),
            "场景分析": tk.BooleanVar(value=True)
        }
        
        for option, var in self.analysis_options.items():
            ttk.Checkbutton(analysis_frame, text=option, variable=var).pack(anchor=tk.W)
        
        # 开始分析按钮
        analyze_button = ttk.Button(analysis_frame, text="开始分析", command=self.start_analysis)
        analyze_button.pack(pady=20)
        
        # 分析状态
        self.analysis_status = ttk.Label(analysis_frame, text="就绪")
        self.analysis_status.pack(pady=10)
        

    
    def create_results_tab(self):
        """创建结果展示标签页"""
        results_tab = ttk.Frame(self.notebook)
        self.notebook.add(results_tab, text="分析结果")
        
        # 结果展示区域
        results_frame = ttk.LabelFrame(results_tab, text="分析结果", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 小说选择
        ttk.Label(results_frame, text="选择小说:").pack(anchor=tk.W, pady=5)
        self.result_novel_var = tk.StringVar()
        self.result_novel_combobox = ttk.Combobox(results_frame, textvariable=self.result_novel_var, width=50)
        self.result_novel_combobox.pack(anchor=tk.W, pady=5)
        
        # 结果类型选择
        ttk.Label(results_frame, text="结果类型:").pack(anchor=tk.W, pady=5)
        self.result_type_var = tk.StringVar(value="词云")
        result_types = ["词云", "词频统计", "人物出场次数", "人物关系图", "情感分析", 
                      "细粒度情感分析", "叙事风格分析", "语言风格分析", "场景分析"]
        ttk.Combobox(results_frame, textvariable=self.result_type_var, values=result_types, width=30).pack(anchor=tk.W, pady=5)
        
        # 显示结果按钮
        show_button = ttk.Button(results_frame, text="显示结果", command=self.show_result)
        show_button.pack(pady=10)
        
        # 结果展示区域
        self.result_canvas_frame = ttk.Frame(results_frame)
        self.result_canvas_frame.pack(fill=tk.BOTH, expand=True, pady=10)
        

    
    def create_settings_tab(self):
        """创建设置标签页"""
        settings_tab = ttk.Frame(self.notebook)
        self.notebook.add(settings_tab, text="设置")
        
        # 设置区域
        settings_frame = ttk.LabelFrame(settings_tab, text="系统设置", padding="10")
        settings_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 分析结果保存路径
        ttk.Label(settings_frame, text="分析结果保存路径:").pack(anchor=tk.W, pady=5)
        self.save_path_var = tk.StringVar(value=os.getcwd())
        ttk.Entry(settings_frame, textvariable=self.save_path_var, width=60).pack(anchor=tk.W, pady=5)
        ttk.Button(settings_frame, text="浏览", command=self.browse_save_path).pack(anchor=tk.W, pady=5)
        
        # 关于按钮
        about_button = ttk.Button(settings_frame, text="关于", command=self.show_about)
        about_button.pack(pady=20)
    
    def upload_file(self):
        """上传文件"""
        file_path = filedialog.askopenfilename(
            title="选择小说文件",
            filetypes=[("文本文件", "*.txt"), ("所有文件", "*.*")]
        )
        
        if file_path:
            try:
                # 复制文件到book目录
                filename = os.path.basename(file_path)
                dest_path = os.path.join('book', filename)
                
                with open(file_path, 'rb') as src:
                    with open(dest_path, 'wb') as dst:
                        dst.write(src.read())
                
                messagebox.showinfo("成功", f"文件 {filename} 上传成功")
                self.refresh_file_list()
                self.refresh_novel_list()
            except Exception as e:
                messagebox.showerror("错误", f"上传失败: {str(e)}")
    
    def delete_file(self):
        """删除选中文件"""
        selected_indices = self.file_list.curselection()
        if not selected_indices:
            messagebox.showwarning("警告", "请选择要删除的文件")
            return
        
        selected_file = self.file_list.get(selected_indices[0])
        file_path = os.path.join('book', selected_file)
        
        if messagebox.askyesno("确认", f"确定要删除文件 {selected_file} 吗？"):
            try:
                os.remove(file_path)
                messagebox.showinfo("成功", f"文件 {selected_file} 删除成功")
                self.refresh_file_list()
                self.refresh_novel_list()
            except Exception as e:
                messagebox.showerror("错误", f"删除失败: {str(e)}")
    
    def start_analysis(self):
        """开始分析"""
        novel_name = self.novel_var.get()
        if not novel_name:
            messagebox.showwarning("警告", "请选择要分析的小说")
            return
        
        self.analysis_status.config(text="分析中...")
        self.root.update()
        
        try:
            # 显示分析进度
            self.analysis_status.config(text="正在准备分析...")
            self.root.update()
            
            # 调用分析函数，只分析选中的小说
            import analyze_novels
            
            # 确保必要的目录存在
            for dir_path in [analyze_novels.WORD_FREQ_DIR, analyze_novels.WORD_CLOUD_DIR, 
                          analyze_novels.CHARACTER_DIR, analyze_novels.SENTIMENT_DIR, 
                          analyze_novels.AUTHOR_DIR]:
                if not os.path.exists(dir_path):
                    os.makedirs(dir_path)
            
            # 读取小说
            file_path = os.path.join('book', f'{novel_name}.txt')
            text = analyze_novels.read_novel(file_path)
            
            # 分词
            words = analyze_novels.segment_text(text)
            
            # 计算词频
            word_freq = analyze_novels.calculate_word_frequency(words)
            
            # 生成词云
            analyze_novels.generate_word_cloud(word_freq, novel_name)
            
            # 保存词频统计
            analyze_novels.save_word_frequency(word_freq, novel_name)
            
            # 分析人物出场次数
            characters = analyze_novels.CHARACTERS.get(novel_name, [])
            character_occurrences = analyze_novels.analyze_character_occurrences(text, characters, novel_name)
            
            # 分析人物社会关系
            analyze_novels.analyze_character_relations(novel_name)
            
            # 情感分析
            sentiment = analyze_novels.analyze_sentiment(words)
            analyze_novels.save_sentiment_analysis(novel_name, *sentiment)
            
            # 题材分析
            themes = analyze_novels.analyze_novel_theme(text, novel_name)
            
            # 叙事风格分析
            narrative_style = analyze_novels.analyze_narrative_style(text, novel_name)
            
            # 语言风格分析
            language_style = analyze_novels.analyze_language_style(words, novel_name)
            
            # 场景分析
            main_scene = analyze_novels.analyze_scenes(text, novel_name)
            
            # 主题建模
            topics = analyze_novels.perform_topic_modeling(text, novel_name)
            
            # 文本摘要
            summary = analyze_novels.generate_text_summary(text, novel_name)
            
            # 实体识别
            entities = analyze_novels.perform_entity_recognition(text, novel_name)
            
            # 关系抽取
            relations = analyze_novels.perform_relation_extraction(text, novel_name)
            
            # 细粒度情感分析
            fine_grained_sentiment = analyze_novels.perform_fine_grained_sentiment_analysis(text, novel_name)
            
            # 生成HTML报告
            analysis = {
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
            analyze_novels.generate_html_report(novel_name, analysis)
            analyze_novels.generate_pdf_report(novel_name, analysis)
            
            self.analysis_status.config(text="分析完成")
            messagebox.showinfo("成功", f"小说 {novel_name} 分析完成")
        except Exception as e:
            self.analysis_status.config(text="分析失败")
            messagebox.showerror("错误", f"分析失败: {str(e)}")
        finally:
            # 刷新小说列表，确保新上传的小说也能被分析
            self.refresh_novel_list()
    
    def show_result(self):
        """显示分析结果"""
        novel_name = self.result_novel_var.get()
        result_type = self.result_type_var.get()
        
        if not novel_name:
            messagebox.showwarning("警告", "请选择小说")
            return
        
        # 清空结果区域
        for widget in self.result_canvas_frame.winfo_children():
            widget.destroy()
        
        # 根据结果类型显示相应的结果
        if result_type == "词云":
            image_path = f"static/word_cloud/{novel_name}_词云.png"
        elif result_type == "词频统计":
            image_path = f"static/word_frequency/{novel_name}_词频统计.png"
        elif result_type == "人物出场次数":
            image_path = f"static/character_analysis/{novel_name}_人物出场次数.png"
        elif result_type == "人物关系图":
            image_path = f"static/character_analysis/{novel_name}_人物关系图.png"
        elif result_type == "情感分析":
            image_path = f"static/sentiment_analysis/{novel_name}_情感分析.png"
        elif result_type == "细粒度情感分析":
            image_path = f"static/sentiment_analysis/{novel_name}_细粒度情感分析.png"
        elif result_type == "叙事风格分析":
            image_path = f"static/author_analysis/{novel_name}_叙事风格分析.png"
        elif result_type == "语言风格分析":
            image_path = f"static/author_analysis/{novel_name}_语言风格分析.png"
        elif result_type == "场景分析":
            image_path = f"static/author_analysis/{novel_name}_场景分析.png"
        else:
            messagebox.showwarning("警告", "无效的结果类型")
            return
        
        if os.path.exists(image_path):
            # 显示图片
            try:
                fig, ax = plt.subplots(figsize=(8, 6))
                img = plt.imread(image_path)
                ax.imshow(img)
                ax.axis('off')
                
                canvas = FigureCanvasTkAgg(fig, master=self.result_canvas_frame)
                canvas.draw()
                canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            except Exception as e:
                messagebox.showerror("错误", f"显示结果失败: {str(e)}")
        else:
            messagebox.showwarning("警告", f"结果文件不存在: {image_path}")
    
    def browse_save_path(self):
        """浏览保存路径"""
        path = filedialog.askdirectory(title="选择保存路径")
        if path:
            self.save_path_var.set(path)
    
    def show_about(self):
        """显示关于信息"""
        about_info = "小说分析系统 v1.0\n\n" \
                    "基于自然语言处理技术的中文小说文本分析软件\n\n" \
                    "功能：\n" \
                    "- 文件上传与管理\n" \
                    "- 词频分析与词云生成\n" \
                    "- 人物分析\n" \
                    "- 情感分析\n" \
                    "- 主题建模\n\n" \
                    "© 2026 小说分析系统"
        messagebox.showinfo("关于", about_info)
    
    def refresh_file_list(self):
        """刷新文件列表"""
        self.file_list.delete(0, tk.END)
        if os.path.exists('book'):
            for file in os.listdir('book'):
                if file.endswith('.txt'):
                    self.file_list.insert(tk.END, file)
    
    def refresh_novel_list(self):
        """刷新小说列表"""
        novels = []
        if os.path.exists('book'):
            for file in os.listdir('book'):
                if file.endswith('.txt'):
                    novels.append(os.path.splitext(file)[0])
        
        self.novel_combobox['values'] = novels
        self.result_novel_combobox['values'] = novels
        
        if novels:
            self.novel_var.set(novels[0])
            self.result_novel_var.set(novels[0])

def main():
    try:
        print("启动小说分析系统...")
        print("初始化Tkinter...")
        root = tk.Tk()
        print("创建应用实例...")
        app = NovelAnalyzer(root)
        print("进入主循环...")
        root.mainloop()
    except Exception as e:
        print(f"错误: {str(e)}")
        import traceback
        traceback.print_exc()
        # 如果无法创建图形界面，显示错误信息
        print("无法创建图形界面，可能是因为环境限制")
        print("请在本地环境中运行此应用")

if __name__ == '__main__':
    main()