# -*- coding: utf-8 -*-
"""
国标规则引擎打分模块
===================
负责加载国标规则库，并根据演练日志中的各项指标进行逐条评分。
支持线性扣分逻辑，返回总分、维度分、扣分明细及总结。
同时集成 DeepSeek AI 大模型进行智能评分，API 调用失败时自动降级到规则引擎评分。

本模块会被 app.py 导入，用于 POST /api/evaluate-drill 接口。
"""

import json
import os
import math
import logging
from openai import OpenAI

logger = logging.getLogger(__name__)

# ============ DeepSeek API 配置 ============
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "sk-ca9a57c04d424c6990eda7aa342409c3")
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")

# AI 评分系统提示词
AI_EVAL_SYSTEM_PROMPT = """你是公路应急管理领域的国标评审专家，熟悉《公路灾害预警与应急抢通技术规程》(JTG/T xxxx)等国家标准。
请根据提供的演练日志数据，按照以下6个维度进行专业评分（每个维度满分100分）：

1. 预警信息管理能力（权重20%）：预警发布及时率、信息覆盖渠道、预警后评估、响应时效
2. 应急处置与抢通效率（权重25%）：信息报送时效、队伍到达时间、半幅抢通时效、资源调拨时效
3. 应急队伍与装备保障（权重20%）：专业抢修配置率、装备完备率、大型装备完好率、物资储备
4. 桥隧应急通行评估（权重15%）：桥涵损伤分级管理、隧道监测频率、便桥架设时效、临时支撑时效
5. 灾毁处治后评估（权重10%）：预警精度评估、应急处置效果评分、灾毁信息归档
6. 应急演练与培训（权重10%）：演练计划数字化覆盖、实战演练频次、演练后评估

评分要求：
- 综合总分 = 各维度得分 × 权重 之和（满分100分）
- 每个维度给出得分(0-100)和扣分原因
- 给出具体的改进建议
- 评分要合理，不要都给满分，根据实际数据客观评价

返回严格JSON格式：
{
  "total_score": 综合总分(0-100的浮点数),
  "grade": "等级(优秀/良好/合格/不合格)",
  "dimensions": [
    {
      "name": "维度名称",
      "score": 维度得分(0-100),
      "weight": 权重(0-1),
      "weighted_score": 加权得分,
      "highlights": ["亮点1"],
      "deductions": [{"item": "扣分项", "points": 扣分值, "reason": "原因"}],
      "suggestions": ["改进建议1"]
    }
  ],
  "overall_comment": "总体评价（2-3句话）",
  "improvement_priorities": ["优先改进事项1", "优先改进事项2"]
}
只返回JSON，不要其他文字。"""


# ============ 全局常量 ============

RULES_FILE = os.path.join(os.path.dirname(__file__), "rules_data.json")

DIMENSION_ORDER = [
    "预警响应",
    "应急处置",
    "装备保障",
    "安全管控",
    "后评估",
]


# ============ 核心函数 ============

def load_rules(rules_path=None):
    """
    加载国标条款规则库。

    :param rules_path: 规则文件路径，默认使用同目录下的 rules_data.json
    :return: 规则列表
    """
    path = rules_path or RULES_FILE
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("rules", [])


def _check_violation(actual_value, standard_value, comparison):
    """
    判断指标是否超标（未达标）。

    :param actual_value: 实际值
    :param standard_value: 标准值
    :param comparison: 比较运算符，支持 "<=" 或 ">="
    :return: 若超标返回 True，否则返回 False
    """
    if comparison == "<=":
        # 实际值不应超过标准值，实际值 > 标准值即为超标
        return actual_value > standard_value
    elif comparison == ">=":
        # 实际值不应低于标准值，实际值 < 标准值即为超标
        return actual_value < standard_value
    else:
        raise ValueError(f"不支持的比较运算符: {comparison}")


def _calculate_deduction(actual_value, standard_value, comparison,
                         deduction_per_unit, unit_size, max_deduction):
    """
    计算单项规则的扣分。

    线性扣分公式：超出量 / unit_size * deduction_per_unit，上限 max_deduction。

    :param actual_value: 实际值
    :param standard_value: 标准值
    :param comparison: 比较运算符
    :param deduction_per_unit: 每单位扣分值
    :param unit_size: 单位大小
    :param max_deduction: 最大扣分上限
    :return: 扣分值（非负数）
    """
    if unit_size <= 0:
        raise ValueError("unit_size 必须大于 0")

    # 计算超出（或不足）量，始终为正数
    if comparison == "<=":
        excess = actual_value - standard_value
    elif comparison == ">=":
        excess = standard_value - actual_value
    else:
        raise ValueError(f"不支持的比较运算符: {comparison}")

    if excess <= 0:
        return 0.0

    # 线性扣分：向上取整，确保部分超标也计入扣分
    units = math.ceil(excess / unit_size)
    deduction = units * deduction_per_unit
    return min(deduction, max_deduction)


def _build_reason(rule, actual_value, deduction):
    """
    生成扣分原因说明文字。

    :param rule: 规则字典
    :param actual_value: 实际值
    :param deduction: 扣分值
    :return: 原因字符串
    """
    if deduction <= 0:
        return f"符合标准（实际值 {actual_value}{rule['unit']}）"
    return (
        f"{rule['check_item']} 未达标："
        f"实际值 {actual_value}{rule['unit']}，"
        f"标准值 {rule['comparison']} {rule['standard_value']}{rule['unit']}，"
        f"扣 {deduction} 分"
    )


def evaluate_drill(drill_log_data, rules=None):
    """
    对单条演练日志进行国标规则评分。

    :param drill_log_data: 演练日志字典，需包含 "metrics" 字段
    :param rules: 规则列表，默认自动加载
    :return: 评分结果字典
    """
    if rules is None:
        rules = load_rules()

    metrics = drill_log_data.get("metrics", {})
    deductions = []
    dimension_scores = {}

    # 初始化各维度分数
    for rule in rules:
        dim = rule["dimension"]
        if dim not in dimension_scores:
            dimension_scores[dim] = {"full_score": 0.0, "score": 0.0}
        dimension_scores[dim]["full_score"] += rule["full_score"]

    for rule in rules:
        dim = rule["dimension"]
        log_field = rule["log_field"]
        full_score = rule["full_score"]

        # 获取实际值，若日志中无此字段则记为 0
        actual_value = metrics.get(log_field, 0)
        if actual_value is None:
            actual_value = 0

        standard_value = rule["standard_value"]
        comparison = rule["comparison"]

        # 计算扣分
        deduction = _calculate_deduction(
            actual_value, standard_value, comparison,
            rule["deduction_per_unit"], rule["unit_size"], rule["max_deduction"]
        )

        # 维度得分累计
        dimension_scores[dim]["score"] += max(full_score - deduction, 0)

        deductions.append({
            "rule_id": rule["id"],
            "clause": rule["clause"],
            "dimension": dim,
            "check_item": rule["check_item"],
            "actual_value": actual_value,
            "standard_value": standard_value,
            "comparison": comparison,
            "deduction": deduction,
            "reason": _build_reason(rule, actual_value, deduction)
        })

    # 组装维度列表，保持固定顺序
    dimensions = []
    total_full = 0.0
    total_score = 0.0
    for dim in DIMENSION_ORDER:
        if dim in dimension_scores:
            ds = dimension_scores[dim]
            dimensions.append({
                "name": dim,
                "score": round(ds["score"], 2),
                "full_score": ds["full_score"]
            })
            total_full += ds["full_score"]
            total_score += ds["score"]

    # 补充未在固定顺序中但存在于规则中的维度
    for dim, ds in dimension_scores.items():
        if dim not in DIMENSION_ORDER:
            dimensions.append({
                "name": dim,
                "score": round(ds["score"], 2),
                "full_score": ds["full_score"]
            })
            total_full += ds["full_score"]
            total_score += ds["score"]

    total_score = round(total_score, 2)
    total_deduction = round(total_full - total_score, 2)

    # 生成总结文字
    summary = _generate_summary(total_score, total_full, deductions, dimensions)

    return {
        "total_score": total_score,
        "total_full_score": total_full,
        "total_deduction": total_deduction,
        "dimensions": dimensions,
        "deductions": deductions,
        "summary": summary
    }


def _generate_summary(total_score, total_full, deductions, dimensions):
    """
    根据评分结果自动生成总结文字。

    :param total_score: 总分
    :param total_full: 满分
    :param deductions: 扣分明细列表
    :param dimensions: 维度分数列表
    :return: 总结字符串
    """
    lines = []
    lines.append(f"本次演练国标综合评分为 {total_score}/{total_full} 分。")

    # 找出扣分项
    violated = [d for d in deductions if d["deduction"] > 0]
    if not violated:
        lines.append("各项指标均符合国标要求，表现优秀。")
    else:
        lines.append(f"共 {len(violated)} 项指标未达标，合计扣 {round(total_full - total_score, 2)} 分。")
        # 列出扣分最多的前3项
        violated_sorted = sorted(violated, key=lambda x: x["deduction"], reverse=True)
        top_issues = violated_sorted[:3]
        issue_descs = [
            f"{item['check_item']}（扣 {item['deduction']} 分）"
            for item in top_issues
        ]
        lines.append(f"主要问题：{', '.join(issue_descs)}。")

    # 维度评价
    dim_evals = []
    for dim in dimensions:
        ratio = dim["score"] / dim["full_score"] if dim["full_score"] > 0 else 1
        if ratio >= 0.95:
            grade = "优秀"
        elif ratio >= 0.85:
            grade = "良好"
        elif ratio >= 0.70:
            grade = "合格"
        else:
            grade = "需改进"
        dim_evals.append(f"{dim['name']}{grade}")
    lines.append("各维度表现：" + "，".join(dim_evals) + "。")

    return "".join(lines)


def evaluate_from_file(filepath, rules=None):
    """
    从 JSON 文件加载演练日志并评分。

    :param filepath: 演练日志文件路径
    :param rules: 规则列表，默认自动加载
    :return: 评分结果字典
    """
    with open(filepath, "r", encoding="utf-8") as f:
        drill_log = json.load(f)
    return evaluate_drill(drill_log, rules)


# ============ 供 app.py 调用的接口函数 ============

def run_ai_evaluation(drill_data, custom_params=None):
    """
    调用 DeepSeek AI 进行智能评分。

    :param drill_data: 漳练日志数据（字典）
    :param custom_params: 用户自定义参数覆盖（字典），可覆盖 drill_data 中的 metrics 值
    :return: AI 评分结果字典，失败时返回 None
    """
    try:
        # 合并自定义参数到演练数据
        merged_data = json.loads(json.dumps(drill_data))  # 深拷贝
        if custom_params and isinstance(custom_params, dict):
            metrics = merged_data.get("metrics", {})
            metrics.update(custom_params)
            merged_data["metrics"] = metrics

        # 构造用户消息：将完整演练日志作为评分依据
        user_message = f"请根据以下演练日志数据进行国标评分：\n\n{json.dumps(merged_data, ensure_ascii=False, indent=2)}"

        client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": AI_EVAL_SYSTEM_PROMPT},
                {"role": "user", "content": user_message}
            ],
            temperature=0.3,
            max_tokens=4096
        )

        raw_content = response.choices[0].message.content.strip()
        logger.info("DeepSeek AI 原始返回: %s", raw_content[:500])

        # 提取 JSON（兼容 markdown 代码块包裹的情况）
        json_str = raw_content
        if "```json" in json_str:
            json_str = json_str.split("```json")[1].split("```")[0].strip()
        elif "```" in json_str:
            json_str = json_str.split("```")[1].split("```")[0].strip()

        ai_result = json.loads(json_str)

        # 标准化 AI 返回格式，确保兼容前端展示
        normalized = _normalize_ai_result(ai_result, merged_data)
        return normalized

    except json.JSONDecodeError as e:
        logger.error("AI 返回 JSON 解析失败: %s", e)
        return None
    except Exception as e:
        logger.error("DeepSeek AI 评分调用失败: %s", e)
        return None


def _normalize_ai_result(ai_result, drill_data):
    """
    将 AI 返回的评分结果标准化，确保与前端展示兼容。

    :param ai_result: AI 返回的原始评分字典
    :param drill_data: 原始演练数据
    :return: 标准化后的评分结果
    """
    # 构建兼容的 dimensions 列表
    dimensions = []
    for dim in ai_result.get("dimensions", []):
        dimensions.append({
            "name": dim.get("name", ""),
            "score": dim.get("score", 0),
            "full_score": 100,
            "weight": dim.get("weight", 0),
            "weighted_score": dim.get("weighted_score", 0),
            "highlights": dim.get("highlights", []),
            "deductions": dim.get("deductions", []),
            "suggestions": dim.get("suggestions", [])
        })

    # 构建兼容的扣分明细（从各维度提取）
    deductions = []
    for dim in ai_result.get("dimensions", []):
        for d in dim.get("deductions", []):
            deductions.append({
                "rule_id": "AI",
                "clause": "AI评审",
                "dimension": dim.get("name", ""),
                "check_item": d.get("item", ""),
                "actual_value": "-",
                "standard_value": "-",
                "comparison": "-",
                "deduction": d.get("points", 0),
                "reason": d.get("reason", "")
            })

    return {
        "source": "AI智能评分",
        "total_score": round(ai_result.get("total_score", 0), 2),
        "total_full_score": 100,
        "total_deduction": round(100 - ai_result.get("total_score", 0), 2),
        "grade": ai_result.get("grade", ""),
        "dimensions": dimensions,
        "deductions": deductions,
        "overall_comment": ai_result.get("overall_comment", ""),
        "improvement_priorities": ai_result.get("improvement_priorities", []),
        "summary": ai_result.get("overall_comment", "") + "\n等级：" + ai_result.get("grade", ""),
        "drill_name": drill_data.get("drill_name", ""),
        "drill_date": drill_data.get("drill_date", "")
    }


def run_evaluation(drill_data, custom_params=None):
    """
    供 app.py Flask 路由调用的统一入口。
    优先使用 DeepSeek AI 进行智能评分，失败时降级到规则引擎评分。

    :param drill_data: 演练日志数据（字典）
    :param custom_params: 用户自定义参数覆盖（字典），可覆盖 metrics 中的值
    :return: 评分结果字典
    """
    # 优先尝试 AI 评分
    ai_result = run_ai_evaluation(drill_data, custom_params)
    if ai_result is not None:
        return ai_result

    # 降级到规则引擎评分
    logger.warning("AI 评分失败，降级到规则引擎评分")
    merged_data = json.loads(json.dumps(drill_data))  # 深拷贝
    if custom_params and isinstance(custom_params, dict):
        metrics = merged_data.get("metrics", {})
        metrics.update(custom_params)
        merged_data["metrics"] = metrics

    fallback_result = evaluate_drill(merged_data)
    fallback_result["source"] = "规则引擎评分（AI降级）"
    return fallback_result


# ============ 本地测试入口 ============

if __name__ == "__main__":
    # 使用示例日志进行本地测试
    sample_path = os.path.join(os.path.dirname(__file__), "sample_drill_log.json")
    result = evaluate_from_file(sample_path)

    print("=" * 50)
    print("国标规则引擎评分结果")
    print("=" * 50)
    print(f"总分: {result['total_score']} / {result['total_full_score']}")
    print(f"总扣分: {result['total_deduction']}")
    print("-" * 50)
    print("各维度得分:")
    for dim in result["dimensions"]:
        print(f"  {dim['name']}: {dim['score']} / {dim['full_score']}")
    print("-" * 50)
    print("扣分明细:")
    for d in result["deductions"]:
        status = "✓" if d["deduction"] == 0 else "✗"
        print(f"  [{status}] {d['rule_id']} {d['check_item']}: {d['reason']}")
    print("-" * 50)
    print("总结:")
    print(result["summary"])
    print("=" * 50)
