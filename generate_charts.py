"""
生成论文数据对比图表并插入 DOCX
================================
生成图表：
  1. F1 对比柱状图（全部 11 组实验）
  2. Precision/Recall/F1 分组柱状图（Top 5 方法）
  3. 各实体类型 F1 分析图（RoBERTa）
  4. Few-shot 示例数量影响折线图
  5. JSON 格式成功率对比
  6. 模型规模-性能散点图
  7. LoRA vs RoBERTa 雷达图
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import os

# ==============================
# 中文字体设置
# ==============================
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 200

OUTPUT_DIR = 'report_figures'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 颜色方案
COLORS = {
    'roberta': '#1a56db',
    'lora': '#2ecc71',
    'gpt': '#e74c3c',
    'qwen_plus': '#f39c12',
    'qwen_05b': '#9b59b6',
    'bg': '#f8f9fa',
    'grid': '#e0e0e0',
}

# ==============================
# 图1: F1 对比柱状图（全部 11 组）
# ==============================
def plot_f1_comparison():
    methods = [
        'RoBERTa\n(全参微调)', 'LLM+LoRA\n(Qwen2.5-3B)',
        'GPT-5.5\nFew-shot k=3', 'GPT-5.5\nFew-shot k=1',
        'GPT-5.5\nZero-shot', 'Qwen-plus\nFew-shot k=1',
        'Qwen-plus\nZero-shot', 'Qwen-plus\nFew-shot k=3',
        'Qwen0.5B\nFew-shot k=3', 'Qwen0.5B\nFew-shot k=1',
        'Qwen0.5B\nZero-shot'
    ]
    f1_scores = [0.7465, 0.7361, 0.6137, 0.6066, 0.5969,
                 0.5127, 0.5000, 0.4826, 0.1109, 0.0914, 0.0803]
    colors_bar = ['#1a56db', '#2ecc71', '#e74c3c', '#e74c3c', '#e74c3c',
                  '#f39c12', '#f39c12', '#f39c12', '#9b59b6', '#9b59b6', '#9b59b6']

    fig, ax = plt.subplots(figsize=(14, 6))
    bars = ax.bar(range(len(methods)), f1_scores, color=colors_bar, width=0.6,
                  edgecolor='white', linewidth=0.8)

    # 数值标注
    for bar, f1 in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                f'{f1:.4f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

    # 梯队标注
    ax.axhline(y=0.74, color='#1a56db', linestyle='--', alpha=0.3, linewidth=1)
    ax.text(10.3, 0.741, '第一梯队 (微调)', fontsize=8, color='#1a56db', alpha=0.6)
    ax.axhline(y=0.58, color='#e74c3c', linestyle='--', alpha=0.3, linewidth=1)
    ax.text(10.3, 0.581, '第二梯队 (GPT-5.5)', fontsize=8, color='#e74c3c', alpha=0.6)
    ax.axhline(y=0.47, color='#f39c12', linestyle='--', alpha=0.3, linewidth=1)
    ax.text(10.3, 0.471, '第三梯队 (Qwen-plus)', fontsize=8, color='#f39c12', alpha=0.6)

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, fontsize=8, rotation=25, ha='right')
    ax.set_ylabel('F1 Score', fontsize=13, fontweight='bold')
    ax.set_title('CLUENER2020 各方法 F1 分数对比', fontsize=15, fontweight='bold', pad=12)
    ax.set_ylim(0, 0.88)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#1a56db', label='全参数微调'),
        Patch(facecolor='#2ecc71', label='LoRA PEFT'),
        Patch(facecolor='#e74c3c', label='GPT-5.5 API'),
        Patch(facecolor='#f39c12', label='Qwen-plus API'),
        Patch(facecolor='#9b59b6', label='Qwen2.5-0.5B 本地'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=9, framealpha=0.9)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig1_f1_comparison.png')
    fig.savefig(path, dpi=250, bbox_inches='tight')
    plt.close()
    print(f'✅ 图1 已生成: {path}')
    return path


# ==============================
# 图2: PRF 分组柱状图（Top 5 方法）
# ==============================
def plot_prf_comparison():
    methods = ['RoBERTa\n(全参微调)', 'LLM+LoRA\n(Qwen2.5-3B)',
               'GPT-5.5\nFew-shot k=3', 'GPT-5.5\nZero-shot',
               'Qwen-plus\nFew-shot k=1']
    precisions = [0.7124, 0.7525, 0.5837, 0.5877, 0.5236]
    recalls = [0.7840, 0.7204, 0.6471, 0.6063, 0.5023]
    f1s = [0.7465, 0.7361, 0.6137, 0.5969, 0.5127]

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - width, precisions, width, label='Precision', color='#3498db', edgecolor='white')
    ax.bar(x, recalls, width, label='Recall', color='#2ecc71', edgecolor='white')
    ax.bar(x + width, f1s, width, label='F1', color='#e74c3c', edgecolor='white')

    # 数值标注
    for i, (p, r, f) in enumerate(zip(precisions, recalls, f1s)):
        ax.text(i - width, p + 0.012, f'{p:.4f}', ha='center', va='bottom', fontsize=7)
        ax.text(i, r + 0.012, f'{r:.4f}', ha='center', va='bottom', fontsize=7)
        ax.text(i + width, f + 0.012, f'{f:.4f}', ha='center', va='bottom', fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=9, rotation=15, ha='right')
    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('Precision / Recall / F1 对比（Top 5 方法）', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 0.90)
    ax.legend(fontsize=11, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig2_prf_comparison.png')
    fig.savefig(path, dpi=250, bbox_inches='tight')
    plt.close()
    print(f'✅ 图2 已生成: {path}')
    return path


# ==============================
# 图3: 各实体类型 F1（RoBERTa）
# ==============================
def plot_entity_type_analysis():
    entities = ['name\n(人名)', 'game\n(游戏)', 'company\n(公司)', 'government\n(政府)',
                'position\n(职位)', 'movie\n(电影)', 'organization\n(组织)',
                'scene\n(场景)', 'address\n(地址)']
    f1s = [0.8806, 0.7702, 0.7661, 0.7583, 0.7568, 0.7344, 0.7241, 0.6541, 0.5988]
    precisions = [0.8670, 0.7440, 0.7114, 0.6759, 0.7500, 0.7344, 0.6983, 0.5789, 0.5760]
    recalls = [0.8946, 0.7983, 0.8299, 0.8636, 0.7638, 0.7344, 0.7518, 0.7516, 0.6234]

    colors_entity = ['#2ecc71' if f >= 0.76 else '#f39c12' if f >= 0.65 else '#e74c3c' for f in f1s]

    fig, ax = plt.subplots(figsize=(12, 5.5))
    x = np.arange(len(entities))
    width = 0.25

    ax.bar(x - width, precisions, width, label='Precision', color='#3498db', edgecolor='white')
    ax.bar(x, recalls, width, label='Recall', color='#2ecc71', edgecolor='white')
    ax.bar(x + width, f1s, width, label='F1', color=colors_entity, edgecolor='white')

    # F1 数值标注
    for i, f in enumerate(f1s):
        ax.text(i + width, f + 0.012, f'{f:.4f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(entities, fontsize=9)
    ax.set_ylabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('RoBERTa 各实体类型识别性能', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=11, loc='lower right')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)

    # 难度标注
    ax.axhline(y=0.76, color='#2ecc71', linestyle='--', alpha=0.2)
    ax.axhline(y=0.65, color='#f39c12', linestyle='--', alpha=0.2)
    ax.text(8.3, 0.77, '容易', fontsize=9, color='#2ecc71', alpha=0.6)
    ax.text(8.3, 0.66, '中等', fontsize=9, color='#f39c12', alpha=0.6)
    ax.text(8.3, 0.58, '困难', fontsize=9, color='#e74c3c', alpha=0.6)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig3_entity_analysis.png')
    fig.savefig(path, dpi=250, bbox_inches='tight')
    plt.close()
    print(f'✅ 图3 已生成: {path}')
    return path


# ==============================
# 图4: Few-shot 示例数量影响
# ==============================
def plot_fewshot_impact():
    k_values = [0, 1, 3]
    gpt_f1 = [0.5969, 0.6066, 0.6137]
    qwen_plus_f1 = [0.5000, 0.5127, 0.4826]
    qwen_05b_f1 = [0.0803, 0.0914, 0.1109]

    fig, ax1 = plt.subplots(figsize=(8, 5.5))

    ax1.plot(k_values, gpt_f1, 'o-', color='#e74c3c', linewidth=2.5, markersize=8, label='GPT-5.5')
    ax1.plot(k_values, qwen_plus_f1, 's-', color='#f39c12', linewidth=2.5, markersize=8, label='Qwen-plus')
    ax1.plot(k_values, qwen_05b_f1, '^-', color='#9b59b6', linewidth=2.5, markersize=8, label='Qwen0.5B')

    # 数值标注
    for k, v in zip(k_values, gpt_f1):
        ax1.annotate(f'{v:.4f}', (k, v), textcoords="offset points", xytext=(0, 12),
                     ha='center', fontsize=9, fontweight='bold', color='#e74c3c')
    for k, v in zip(k_values, qwen_plus_f1):
        ax1.annotate(f'{v:.4f}', (k, v), textcoords="offset points", xytext=(0, 12),
                     ha='center', fontsize=9, fontweight='bold', color='#f39c12')
    for k, v in zip(k_values, qwen_05b_f1):
        ax1.annotate(f'{v:.4f}', (k, v), textcoords="offset points", xytext=(0, 12),
                     ha='center', fontsize=9, fontweight='bold', color='#9b59b6')

    ax1.set_xticks(k_values)
    ax1.set_xticklabels(['Zero-shot\n(k=0)', 'Few-shot\n(k=1)', 'Few-shot\n(k=3)'], fontsize=11)
    ax1.set_ylabel('F1 Score', fontsize=13, fontweight='bold')
    ax1.set_title('示例数量对 Few-shot 性能的影响', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11, loc='lower right')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)
    ax1.grid(alpha=0.3)
    ax1.set_ylim(0, 0.70)

    # 提升幅度标注
    ax1.annotate('+2.8%', xy=(2, 0.6137), xytext=(1.4, 0.64),
                 arrowprops=dict(arrowstyle='->', color='#e74c3c', lw=1.5),
                 fontsize=9, color='#e74c3c', fontweight='bold')
    ax1.annotate('+38.1%', xy=(2, 0.1109), xytext=(1.4, 0.16),
                 arrowprops=dict(arrowstyle='->', color='#9b59b6', lw=1.5),
                 fontsize=9, color='#9b59b6', fontweight='bold')

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig4_fewshot_impact.png')
    fig.savefig(path, dpi=250, bbox_inches='tight')
    plt.close()
    print(f'✅ 图4 已生成: {path}')
    return path


# ==============================
# 图5: JSON 格式成功率对比
# ==============================
def plot_json_success_rate():
    methods = ['RoBERTa\n(微调)', 'LLM+LoRA\n(微调)',
               'GPT-5.5\nZero-shot', 'GPT-5.5\nFew-shot',
               'Qwen-plus\nZero-shot', 'Qwen-plus\nFew-shot',
               'Qwen0.5B\nZero-shot', 'Qwen0.5B\nFew-shot']
    rates = [1.0, 1.0, 0.96, 0.97, 0.83, 0.92, 0.71, 0.885]
    colors_json = ['#1a56db', '#2ecc71', '#e74c3c', '#e74c3c',
                   '#f39c12', '#f39c12', '#9b59b6', '#9b59b6']

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(methods)), rates, color=colors_json, width=0.6,
                  edgecolor='white', linewidth=0.8)

    for bar, rate in zip(bars, rates):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                f'{rate:.0%}', ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(methods, fontsize=9, rotation=20, ha='right')
    ax.set_ylabel('JSON 格式成功率', fontsize=13, fontweight='bold')
    ax.set_title('各方法输出格式稳定性对比', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=1.0, color='#2ecc71', linestyle='--', alpha=0.4, linewidth=1)
    ax.text(7.3, 1.01, '完美 (100%)', fontsize=9, color='#2ecc71', alpha=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig5_json_success.png')
    fig.savefig(path, dpi=250, bbox_inches='tight')
    plt.close()
    print(f'✅ 图5 已生成: {path}')
    return path


# ==============================
# 图6: LoRA vs RoBERTa 雷达图
# ==============================
def plot_lora_vs_roberta_radar():
    categories = ['F1', 'Precision', 'Recall', '存储效率', '训练效率']
    # 归一化到 0-1 区间
    roberta_values = [0.7465/0.8, 0.7124/0.8, 0.7840/0.8, 0.1, 0.1]  # 存储和训练效率低
    lora_values = [0.7361/0.8, 0.7525/0.8, 0.7204/0.8, 0.95, 0.95]   # 存储和训练效率高

    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    roberta_values += roberta_values[:1]
    lora_values += lora_values[:1]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    ax.fill(angles, roberta_values, alpha=0.15, color='#1a56db')
    ax.plot(angles, roberta_values, 'o-', linewidth=2, color='#1a56db', label='RoBERTa (全参微调)', markersize=6)

    ax.fill(angles, lora_values, alpha=0.15, color='#2ecc71')
    ax.plot(angles, lora_values, 'o-', linewidth=2, color='#2ecc71', label='LoRA (Qwen2.5-3B)', markersize=6)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=12, fontweight='bold')
    ax.set_ylim(0, 1.1)
    ax.set_title('LoRA vs RoBERTa 综合能力对比', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig6_lora_vs_roberta_radar.png')
    fig.savefig(path, dpi=250, bbox_inches='tight')
    plt.close()
    print(f'✅ 图6 已生成: {path}')
    return path


# ==============================
# 图7: 模型规模-性能散点图
# ==============================
def plot_scale_vs_performance():
    models = ['Qwen0.5B\nZero-shot', 'Qwen0.5B\nFew-shot k=3',
              'RoBERTa\n(102M)', 'Qwen-plus\nAPI',
              'LLM+LoRA\n(3B)', 'GPT-5.5\nAPI']
    # 使用 log 尺度显示参数量
    params = [0.5, 0.5, 102, 5000, 3000, 10000]  # MB 量级估计
    f1s = [0.0803, 0.1109, 0.7465, 0.5000, 0.7361, 0.6137]
    colors_scatter = ['#9b59b6', '#9b59b6', '#1a56db', '#f39c12', '#2ecc71', '#e74c3c']
    markers = ['^', '^', 'o', 's', 'D', '*']
    sizes = [80, 80, 120, 100, 150, 200]

    fig, ax = plt.subplots(figsize=(9, 6))
    for i in range(len(models)):
        ax.scatter(params[i], f1s[i], c=colors_scatter[i], s=sizes[i],
                   marker=markers[i], edgecolors='white', linewidth=1.5,
                   zorder=5, alpha=0.85)
        offset_x = params[i] * 1.4
        ax.annotate(models[i].replace('\n', ' '), (params[i], f1s[i]),
                    xytext=(offset_x, f1s[i] + 0.02),
                    fontsize=9, fontweight='bold',
                    ha='center', va='bottom')

    ax.set_xscale('log')
    ax.set_xlabel('模型参数量 (MB, 对数尺度)', fontsize=12, fontweight='bold')
    ax.set_ylabel('F1 Score', fontsize=12, fontweight='bold')
    ax.set_title('模型规模 vs NER 性能', fontsize=14, fontweight='bold')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(alpha=0.3)
    ax.set_xlim(0.3, 30000)

    # 标注区域
    ax.axhspan(0.7, 0.8, alpha=0.05, color='#2ecc71')
    ax.text(0.5, 0.75, '微调方法\n(F1≈0.74)', fontsize=9, color='#2ecc71', alpha=0.5)
    ax.axhspan(0.45, 0.65, alpha=0.05, color='#3498db')
    ax.text(0.5, 0.55, '大模型 API\n(F1≈0.50-0.61)', fontsize=9, color='#3498db', alpha=0.5)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, 'fig7_scale_vs_performance.png')
    fig.savefig(path, dpi=250, bbox_inches='tight')
    plt.close()
    print(f'✅ 图7 已生成: {path}')
    return path


# ==============================
# 主函数：生成所有图表
# ==============================
def generate_all_figures():
    paths = []
    paths.append(plot_f1_comparison())
    paths.append(plot_prf_comparison())
    paths.append(plot_entity_type_analysis())
    paths.append(plot_fewshot_impact())
    paths.append(plot_json_success_rate())
    paths.append(plot_lora_vs_roberta_radar())
    paths.append(plot_scale_vs_performance())
    print(f'\n✅ 全部 {len(paths)} 张图表已生成到 {OUTPUT_DIR}/')
    return paths


if __name__ == '__main__':
    generate_all_figures()
