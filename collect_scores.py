#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
收集所有benchmark的评分结果并保存为JSON
Collect all benchmark scores and save as JSON
"""
import json
import pandas as pd
import os
from pathlib import Path
import argparse

def collect_all_scores(base_path, model_name, judge_model, results_dir="results"):
    """收集所有benchmark的分数"""
    
    # 所有benchmark名称
    bench_names = [
        "Activity",
        "Object-existence", 
        "Object-affordance",
        "Object-attribute",
        "Localization-location",
        "Localization-spatial",
        "Planning-assistance",
        "Planning-navigation",
        "Forecast",
        "Reasoning-comparing",
        "Reasoning-counting",
        "Reasoning-situated"
    ]
    
    # 映射到论文中的简称
    name_mapping = {
        "Activity": "Activity",
        "Object-existence": "Exist",
        "Object-affordance": "Afford",
        "Object-attribute": "Attr",
        "Localization-location": "Loc",
        "Localization-spatial": "Spatial",
        "Planning-assistance": "Assist",
        "Planning-navigation": "Nav",
        "Forecast": "Forecast",
        "Reasoning-comparing": "Compar",
        "Reasoning-counting": "Count",
        "Reasoning-situated": "Situated"
    }
    
    results = {
        "model": model_name,
        "judge": judge_model,
        "benchmarks": {},
        "summary": {
            "total_instances": 0,
            "average_score": 0.0
        }
    }
    
    total_score = 0.0
    total_instances = 0
    
    for bench in bench_names:
        input_file = f"{base_path}/{results_dir}/{bench}/model_judgment/{judge_model}_single.jsonl"
        
        if not os.path.exists(input_file):
            print(f"警告: 文件不存在 {input_file}")
            continue
            
        try:
            df = pd.read_json(input_file, lines=True)
            df = df[df["model"] == model_name]
            df = df[df["score"] != -1]
            
            num_instances = len(df)
            if num_instances > 0:
                avg_score = df["score"].mean()
                score_percentage = avg_score * 100  # 转换为百分比
                
                short_name = name_mapping.get(bench, bench)
                results["benchmarks"][short_name] = {
                    "full_name": bench,
                    "instances": num_instances,
                    "score": round(avg_score, 4),
                    "score_percentage": round(score_percentage, 2)
                }
                
                total_score += avg_score * num_instances
                total_instances += num_instances
            else:
                print(f"警告: {bench} 没有有效数据")
                
        except Exception as e:
            print(f"错误: 处理 {bench} 时出错: {e}")
    
    # 计算总平均分
    if total_instances > 0:
        overall_avg = total_score / total_instances
        results["summary"]["total_instances"] = total_instances
        results["summary"]["average_score"] = round(overall_avg, 4)
        results["summary"]["average_percentage"] = round(overall_avg * 100, 2)
    
    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_path", default="/playpen-shared/ruichen/projects/AR/EgoThink")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--model_name", default="qwen-omni")
    parser.add_argument("--judge_model", default="gpt-4.1")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    base_path = args.base_path
    model_name = args.model_name
    judge_model = args.judge_model
    results_dir = args.results_dir
    output_file = args.output or f"{base_path}/{results_dir}/{model_name}_scores_{judge_model}.json"
    
    print("正在收集评分结果...")
    results = collect_all_scores(base_path, model_name, judge_model, results_dir)
    
    # 保存为JSON
    Path(os.path.dirname(output_file)).mkdir(parents=True, exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 结果已保存到: {output_file}")
    print(f"\n{'='*60}")
    print(f"模型: {model_name}")
    print(f"评判模型: {judge_model}")
    print(f"总样本数: {results['summary']['total_instances']}")
    print(f"平均分数: {results['summary']['average_score']} ({results['summary']['average_percentage']}%)")
    print(f"{'='*60}\n")
    
    print("各维度得分:")
    print(f"{'维度':<15} {'完整名称':<25} {'样本数':<10} {'得分':<10} {'百分比'}")
    print("-" * 80)
    for short_name, data in results['benchmarks'].items():
        print(f"{short_name:<15} {data['full_name']:<25} {data['instances']:<10} "
              f"{data['score']:<10.4f} {data['score_percentage']:.2f}%")
    
    print(f"\n与基准模型对比 (来自论文):")
    print(f"{'模型':<20} {'平均分'}")
    print("-" * 40)
    print(f"{'GPT-4V(ision)':<20} 65.5%")
    print(f"{'LLaVA-1.5-13B':<20} 55.3%")  
    print(f"{'LLaVA-13B-Llama2':<20} 55.1%")
    print(f"{'InstructBLIP-11B':<20} 51.1%")
    print(f"{'BLIP-2-11B':<20} 49.6%")
    print(f"{'LLaVA-7B':<20} 49.6%")
    print(f"{model_name:<20} {results['summary']['average_percentage']:.1f}%")
